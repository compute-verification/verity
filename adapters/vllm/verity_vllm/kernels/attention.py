"""The attention kernels: grouped-query attention's rotation; and the sparse latent attention kernels on the fp8
latent cache: the cache write, the indexer's keys, the query's absorption and rope, the indexer, and the attention with
its dense prefills."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import ClassVar

from operations.attention import indexer as index_ops, mha_prefill, sparse_mla as sparse_attention
from operations.linear import matmul
from operations.norm import rmsnorm
from operations.position import rope
from operations.select import gather, topk as top_k
from verity.circuits.defs import FunctionDefinition

from ..advice import Span
from ..configuration import Configuration
from ..errors import Refused
from ..model.describe import Attention, Indexer, Model, SparseMLA
from ..model.weights import ceil_div
from ..pins import CANONICAL_DSA_TOPK, Pin
from .kernel import (
    Advice,
    Argument,
    Columns,
    Builder,
    Call,
    Entry,
    Gather,
    Launch,
    Paged,
    Place,
    Rows,
    Invocation,
    Kernel,
    Operand,
    Signature,
    ViewRule,
    Window,
    Wired,
    column_runs,
    layer,
    relabel,
    shifted,
    tokens,
)
from .single_launch import epsilon_operand, operand, parameter

Q_SCALE = 1.0
"""The query's quantization scale over the fp8 latent cache."""
K_SCALE = 1.0
"""vLLM's k_scale of an MLA layer, which no checkpoint sets: the fp8 cache's output scale."""
CACHE_BITS = 8
TILE_KV = 128
"""The TRT-LLM-gen kernels' key tile."""
MAX_LOGITS_MB = "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB"
GATHERED = 40
"""vLLM's indexer prefill workspace in keys a ``max_model_len`` (`get_max_prefill_buffer_size`)."""
INDEXER_SCALE_BLOCK = 128
"""The indexer cache's keys a f32 scale."""
INDEXER_KV_BLOCKS = (64,)
"""The KV block sizes vLLM's sparse indexer backend takes on CUDA (`DeepseekV32IndexerBackend`): a configuration of a
model with an indexer states one of them as its engine's `block_size`, or the engine finds no common block size."""


def decode_logits(configuration: Configuration) -> int:
    """The f32 words of the largest logits vLLM's sparse indexer allocates in one decode launch
    (`fp8_fp4_paged_mqa_logits`: a row per decode request and query token, ``max_model_len`` columns): ``max_num_seqs``
    requests, or as many as ``max_num_batched_tokens`` holds, its kernel warm-up's launch among them. vLLM's memory
    profile reserves none of it."""
    e, query = configuration.engine, 1 + (configuration.drafting.tokens if configuration.drafting else 0)
    return query * min(int(e["max_num_seqs"]), int(e["max_num_batched_tokens"]) // query) * int(e["max_model_len"])


def indexer_key_bytes(ix: Indexer) -> int:
    """A token's bytes in an indexer cache: its fp8 key and a f32 scale each `INDEXER_SCALE_BLOCK` of it."""
    return ix.dim + ix.dim // INDEXER_SCALE_BLOCK * 4


def kv_bytes(a: Attention | SparseMLA, kv_format: str) -> int:
    """A token's bytes in one layer's caches at the rank, at ``kv_format``: its keys and values; or its latent with the
    rope part, and the indexer's key where the layer has an indexer of its own."""
    width = 1 if kv_format == "fp8" else 2
    if isinstance(a, Attention):
        return 2 * a.kv_heads * a.head_dim * width
    return (a.kv_latent + a.rope) * width + (indexer_key_bytes(a.indexer) if a.indexer.own else 0)


def logits_budget(configuration: Configuration) -> int:
    """vLLM's indexer prefill logits budget in f32 words: `MAX_LOGITS_MB` mebibytes, 512 where the configuration's
    environment leaves it unset. Its memory profile reserves it, and past it it splits a prefill (`prefill_chunks`)."""
    return int(configuration.environment.get(MAX_LOGITS_MB, "512")) * 1024 * 1024 // 4


def prefill_chunks(rows: Split, configuration: Configuration) -> list[tuple[range, range]]:
    """vLLM's launches of a step's indexer prefills (`split_indexer_prefill_chunks`), in order: each the prefills whose
    keys its logits read, by index into ``rows.prefills``, and its query rows among theirs. Prefills join a chunk while
    its keys stay within the workspace and its rows times its keys within `logits_budget`; a prefill past either is a
    chunk alone; and a chunk's rows are cut into launches of the most rows whose logits over its keys the budget holds,
    one at least."""
    workspace, budget = GATHERED * int(configuration.engine["max_model_len"]), logits_budget(configuration)
    out: list[tuple[range, range]] = []
    spans, end = rows.prefills, 0
    while end < len(spans):
        start, m, n = end, 0, 0
        while end < len(spans) and n + spans[end].start + spans[end].length <= workspace and \
                (m + spans[end].length) * (n + spans[end].start + spans[end].length) <= budget:
            m, n, end = m + spans[end].length, n + spans[end].start + spans[end].length, end + 1
        if end == start:
            m, n, end = spans[end].length, spans[end].start + spans[end].length, end + 1
        step = max(1, budget // n)
        out += [(range(start, end), range(q, min(q + step, m))) for q in range(0, m, step)]
    return out


ROTARY = "_C.rotary_embedding.default"
INDEXER = "vllm.model_executor.layers.sparse_attn_indexer."
MQA_LOGITS, PAGED_MQA_LOGITS = INDEXER + "fp8_fp4_mqa_logits", INDEXER + "fp8_fp4_paged_mqa_logits"
"""DeepGEMM's indexer logits, entered where the indexer binds them."""
GATHER_KEYS = "_C_cache_ops.cp_gather_indexer_k_quant_cache.default"
"""The prefill's copy of its requests' indexer keys and scales out of the paged cache, which its logits read."""
NORM_ROPE = "vllm.models.deepseek_v32.common.kernels._fused_norm_rope_kernel"
FUSED_Q = "vllm.models.deepseek_v32.nvidia.ops.fused_q_cutedsl.fused_q_cutedsl"
TO_SLOTS = "vllm.v1.attention.backends.mla.sparse_utils.ConvertReqIndexToGlobalIndexKernel.kernel"

TOKEN, WHOLE = Rows.PER_TOKEN, Rows.WHOLE
UNLOCATED, STRIDED = ViewRule.UNLOCATED, ViewRule.STRIDED
SLOTS = "slot_mapping_ptr"


def _slot_rows(width: int) -> Paged:
    """A cache whose slots hold ``width`` elements each from a block's first, written at the fused norm-rope kernel's
    slot mapping: its ``slot_idx // block_size`` block at ``slot_idx % block_size`` entries."""
    return Paged(slots=SLOTS, dim=1, start=0, stride=width, width=width, tables=())


def _cut(place: Argument) -> Argument:
    """``place``, an argument holding every column of its operand, reading the columns its operand names."""
    return replace(place, cut=place.holds.columns)


def _selected(t: int, keys: int, width: int) -> Argument:
    """Launch row ``t``'s first ``keys`` cache rows of ``width`` elements, at the slots `to_slots` wrote into row ``t``
    of the attention's page table, in the selection's order: a short row's selection is its positions in order."""
    return Argument(argument="kv_cache", rows=(Window(start=(0, 0), size=(keys, width), order=(0, 1), repeat=1),),
                    view=Paged(slots="block_tables", dim=2, start=0, stride=width, width=width, tables=(t,), direct=True),
                    holds=Operand(name="kv"))


def _slot_scales(block: int, width: int) -> Paged:
    """The indexer cache's f32 key scales, seen as f32: in a block, after its ``block`` slots of ``width`` fp8 keys,
    one a slot."""
    return Paged(slots=SLOTS, dim=1, start=block * width // 4, stride=1, width=1, tables=())


def _call(definition: FunctionDefinition, statics: dict[str, object], inputs: Mapping[str, Place],
          outputs: dict[str, Argument], rows: range | None) -> Call:
    return Call(definition=definition, statics=statics, inputs=inputs, outputs=outputs, rows=rows)


def long_row_keys(keys: int, topk: int) -> int:
    """The size class a row of more than ``topk`` keys is selected over: its keys rounded up to a multiple of ``topk``."""
    return ceil_div(keys, topk) * topk


def rotary(head_size: int, neox: bool, writes: tuple[str, ...]) -> Signature:
    """`_C.rotary_embedding` over ``writes`` in place, each read and written at its token and head strides; its
    constants are the rotary embedding's ``head_size`` and ``is_neox`` style (`RotaryEmbedding.forward_cuda`)."""
    return Signature(ROTARY, Entry.DISPATCHER, writes=writes, constants={"head_size": head_size, "is_neox": neox})


def ragged_constants(requests: int, longest: int, scale: float) -> dict[str, int | bool | str]:
    """`trtllm_ragged_attention_deepseek`'s constants as vLLM's prefill without context calls it
    (`TrtllmRaggedPrefillBackend.run_prefill_new_tokens`): ``requests`` prefills, its query and key lengths both the
    ``longest``'s, causal, no log-sum-exp; and FlashInfer's defaults for what vLLM leaves out (its backend, no SAGE
    blocks)."""
    return {"backend": "trtllm-gen", "batch_size": requests, "bmm1_scale": repr(float(scale)), "bmm2_scale": "1.0",
            "enable_pdl": False, "is_causal": True, "max_kv_len": longest, "max_q_len": longest,
            **{f"num_elts_per_sage_attn_blk.{i}": 0 for i in range(4)}, "o_sf_scale": "1.0", "return_lse": False,
            "window_left": -1}


@dataclass(frozen=True, kw_only=True)
class Rotary:
    """vLLM's `_C.rotary_embedding` over grouped-query attention's query and key in place: each launch row's heads
    rotated by the table's row at its position, a head's two halves paired (NeoX)."""

    def launches(self, invocation: Invocation, model: Model, configuration: Configuration) -> tuple[Launch, ...]:
        a = layer(model, invocation.layer).attention
        if not isinstance(a, Attention):
            raise Refused("kernel-missing", f"layer {invocation.layer} is not grouped-query attention")
        if model.rope.interleaved or model.rope.dim != a.head_dim:
            raise Refused("kernel-missing", f"{invocation.module}: a rotation of {model.rope.dim} of {a.head_dim} dimensions"
                                       f"{' pairing adjacent ones' if model.rope.interleaved else ''}")
        every, cs = range(invocation.launch_tokens), operand("cos_sin_cache", "rope")
        return (Launch(signature=rotary(a.head_dim, True, ("query", "key")), calls=tuple(
            _call(rope.RotaryEmbedding, rope.launch(routine="vllm", heads=heads, head_dim=a.head_dim, rotary_dim=a.head_dim,
                                                    is_neox=True), {"x": operand(argument, name, view=STRIDED), "cos_sin": cs},
                  {"out": operand(argument, name, view=STRIDED)}, every)
            for argument, name, heads in (("query", "q", a.heads), ("key", "k", a.kv_heads)))),)


def sparse_mla(model: Model, invocation: Invocation, configuration: Configuration) -> SparseMLA:
    attention = layer(model, invocation.layer).attention
    if not isinstance(attention, SparseMLA):
        raise Refused("kernel-missing", f"layer {invocation.layer} is not sparse MLA")
    if configuration.kv_cache_dtype != "fp8":
        raise Refused("kernel-missing", f"sparse MLA over a {configuration.kv_cache_dtype} latent cache")
    return attention


DECODE_ROWS = {8: 128, 16: 128, 32: 128, 64: 256, 128: 1024}
"""vLLM's FlashInfer sparse MLA backend's most rows of a decode, by the rank's heads (1024 at any other count), raised to a
verify step's rows where those are more: the attention's split of a step, which the indexer does not share."""


@dataclass(frozen=True, kw_only=True)
class Split:
    """A pass's tokens as one part of sparse MLA splits them: ``keys`` each token's key count, the first ``decode`` of
    them its decodes' and the rest its ``prefills``'."""

    keys: tuple[int, ...]
    decode: int
    prefills: tuple[Span, ...]


def split(invocation: Invocation, rows: int) -> Split:
    """vLLM's split of a step at ``rows``, a decode's most rows: the requests from the first one longer are prefills.
    Refused for a prefill before a decode, which the batch's order never makes."""
    keys = tuple(s.start + i + 1 for s in invocation.spans for i in range(s.length))
    long = [i for i, s in enumerate(invocation.spans) if s.length > rows]
    if long and any(s.length <= rows for s in invocation.spans[long[0]:]):
        raise Refused("kernel-missing", f"step at layer {invocation.layer}: a prefill before a decode in the batch's order")
    prefills = invocation.spans[long[0]:] if long else ()
    return Split(keys=keys, decode=len(keys) - sum(s.length for s in prefills), prefills=prefills)


def indexer_split(invocation: Invocation, configuration: Configuration) -> Split:
    """The indexer's split: past a verify step's rows, the prefill path, whatever its keys."""
    return split(invocation, 1 + (configuration.drafting.tokens if configuration.drafting else 0))


def attention_split(a: SparseMLA, invocation: Invocation, configuration: Configuration) -> tuple[Split, bool]:
    """The attention's split, and whether its prefills run dense: each with at most top-k keys. Past them every row runs
    as a decode; masked MHA, the other route past top-k, never runs on an fp8 cache."""
    drafted = configuration.drafting.tokens if configuration.drafting else 0
    rows = split(invocation, max(DECODE_ROWS.get(a.heads, 1024), 1 + drafted))
    return rows, bool(rows.prefills) and max(s.start + s.length for s in rows.prefills) <= a.indexer.topk


@dataclass(frozen=True, kw_only=True)
class NormRope:
    """The fused norm-and-rope launch: the query latent's norm, the key latent's norm and rope into the fp8 cache, and,
    where the operation has the indexer's keys, the indexer key's norm, rope and quantization into its cache."""

    def launches(self, invocation: Invocation, model: Model, configuration: Configuration) -> tuple[Launch, ...]:
        a = sparse_mla(model, invocation, configuration)
        every, ql, w = range(tokens(invocation)), a.q_latent, a.kv_latent + a.rope
        calls = [_call(rmsnorm.RmsNorm, rmsnorm.launch("triton_block", invocation.launch_tokens, ql, None, warps=4),
                       {"x": operand("q_c_ptr", "qkv", columns=column_runs(0, ql)),
                        "weight": parameter("q_rms_norm_w_ptr", "q_a_layernorm.weight"), "eps": epsilon_operand()},
                       {"out": operand("q_c_out_ptr", "qa")}, every),
                 _call(index_ops.LatentCacheRow, {"latent_width": a.kv_latent, "rope_width": a.rope, "epsilon": model.eps,
                                                "format": "e4m3", "group_size": None},
                       {"kv": replace(operand("kv_ptr", "qkv", columns=column_runs(ql, w)), joined=("kpe_ptr",)), "weight": parameter("kv_rms_norm_w_ptr", "kv_a_layernorm.weight"),
                        "rotary": operand("kpe_rope_cos_sin_cache_ptr", "rope"), "scale": parameter("mla_cache_scale_ptr", "_k_scale")},
                       {"latent": replace(operand("kv_out_ptr", "latent"), joined=("kpe_out_ptr",)), "cache": operand("mla_cache_ptr", "kv", TOKEN, _slot_rows(w))}, every)]
        writes = ["q_c_out_ptr", "kv_out_ptr", "kpe_out_ptr", "mla_cache_ptr"]
        if "wk" in invocation.operands:
            ix = a.indexer
            calls.append(_call(index_ops.IndexerKey, {"width": ix.dim, "rope_width": a.rope, "epsilon": ix.eps},
                               {"key": operand("index_k_ptr", "wk", columns=column_runs(0, ix.dim)),
                                "weight": parameter("index_k_layer_norm_w_ptr", "indexer.k_norm.weight"),
                                "bias": parameter("index_k_layer_norm_bias_ptr", "indexer.k_norm.bias"),
                                "rotary": operand("index_k_rope_cos_sin_cache_ptr", "rope")},
                               {"k": operand("indexer_cache_ptr", "keys", TOKEN, _slot_rows(ix.dim)),
                                "ks": operand("indexer_cache_scale_ptr", "key_scales", TOKEN,
                                              _slot_scales(int(configuration.engine["block_size"]), ix.dim))}, every))
            writes += ["indexer_cache_ptr", "indexer_cache_scale_ptr"]
        return (Launch(signature=Signature(NORM_ROPE, Entry.TRITON, writes=tuple(writes), grid=(invocation.launch_tokens, 4), warps=4,
                                      constants=norm_rope_constants(a, model, configuration, "wk" in invocation.operands,
                                                                    invocation.launch_tokens),
                                      scratch=("topk_indices_ptr",) if "wk" in invocation.operands else ()),
                       calls=tuple(calls)),)


def norm_rope_constants(a: SparseMLA, model: Model, configuration: Configuration, indexer: bool, rows: int
                        ) -> dict[str, int | bool | str]:
    """`fused_norm_rope`'s arguments to the kernel other than tensors, on the fp8 latent cache: a layer without the
    indexer passes one-element dummies for its keys and no indexer cache. Each output is a fresh `empty_like` of its
    input, a column slice of the joined latent projection, which keeps the input's row stride at one row only."""
    ix, joined, entry = a.indexer, a.q_latent + a.kv_latent + a.rope, a.kv_latent + a.rope
    block = int(configuration.engine["block_size"])
    k_dim = ix.dim if indexer else 1
    out = joined if rows == 1 else None
    return {"HAS_INDEXER": indexer, "INDEX_ROPE_INTERLEAVE": ix.interleaved, "USE_PDL": configuration.card.capability[0] >= 9,
            "Q_DIM": a.q_latent, "Q_BLOCK_SIZE": 1 << (a.q_latent - 1).bit_length(), "KV_DIM": a.kv_latent,
            "KPE_HALF_ROT_DIM": a.rope // 2, "INDEX_K_HALF_ROT_DIM": a.rope // 2, "INDEX_K_DIM": k_dim,
            "INDEX_K_BLOCK_SIZE": 1 << (k_dim - 1).bit_length(), "MLA_CACHE_BLOCK_SIZE": block, "MLA_CACHE_FP8": True,
            "MLA_CACHE_DS_MLA": False, "MLA_NUM_TILES": 1, "MLA_TILE_DIM": 1, "TOPK": ix.topk, "TOPK_BLOCK_SIZE": 1024,
            "q_rms_eps": repr(float(model.eps)), "kv_rms_eps": repr(float(model.eps)),
            "index_k_layer_norm_eps": repr(float(ix.eps if indexer else 1e-6)),
            "q_c_stride": joined, "kv_stride": joined, "kpe_stride": joined, "q_c_out_stride": out or a.q_latent,
            "kv_out_stride": out or a.kv_latent, "kpe_out_stride": out or a.rope, "index_k_out_stride": 0,
            "index_k_stride": ix.dim + ix.heads if indexer else 1, "kpe_rope_cos_sin_cache_stride": a.rope,
            "index_k_rope_cos_sin_cache_stride": a.rope, "indexer_cache_block_size": block if indexer else 1,
            "indexer_cache_stride": ix.dim + ix.dim // 128 * 4 if indexer else 0, "mla_cache_entry_stride": entry,
            "mla_cache_block_stride": block * entry, "topk_indices_stride": ix.topk}


@dataclass(frozen=True, kw_only=True)
class BatchedLinear:
    """`aten.bmm` of each token's heads against the latent absorption ``parameter``, ``dot`` the tensor-core step;
    with ``into``, into the caller's buffer (`aten.bmm.out`)."""

    dot: FunctionDefinition
    parameter: str
    into: bool = False

    def launches(self, invocation: Invocation, model: Model, configuration: Configuration) -> tuple[Launch, ...]:
        heads = sparse_mla(model, invocation, configuration).heads
        k, n = invocation.features
        symbol, out = ("aten.bmm.out", "out") if self.into else ("aten.bmm.default", "return")
        return (Launch(signature=Signature(symbol, Entry.DISPATCHER, writes=(out,) if self.into else ()), calls=(
            _call(matmul.Matmul, matmul.launch_statics({"kernel": "nosplit"}, depth=k // heads, width=n // heads, step=self.dot,
                                                       batch=heads),
                  {"x": replace(operand("self", "x", view=STRIDED), rows_dim=1), "weight": parameter("mat2", self.parameter, STRIDED)},
                  {"out": replace(operand(out, "y", view=STRIDED), rows_dim=1)},
                  range(tokens(invocation))),)),)


@dataclass(frozen=True, kw_only=True)
class FusedQ:
    """The fused query launch: the absorbed query's rope and fp8 quantization and, where the operation has the
    indexer's query, the indexer query's rope and quantization and its head weights."""

    def launches(self, invocation: Invocation, model: Model, configuration: Configuration) -> tuple[Launch, ...]:
        a = sparse_mla(model, invocation, configuration)
        every, d = range(tokens(invocation)), a.nope + a.rope
        calls = [_call(sparse_attention.SparseMlaAttentionQuery,
                       {"heads": a.heads, "latent_width": a.kv_latent, "rope_width": a.rope, "query_scale": Q_SCALE},
                       {"nope": operand("ql_nope", "ql", view=STRIDED), "rope": operand("q_pe", "q", view=STRIDED, columns=column_runs(a.nope, a.rope, d, a.heads)),
                        "rotary": operand("rope_cache", "rope")}, {"q": operand("mqa_output", "mq")}, every)]
        writes = ["mqa_output"]
        if "iq" in invocation.operands:
            ix = a.indexer
            calls.append(_call(index_ops.IndexerQuery, {"heads": ix.heads, "width": ix.dim, "rope_width": a.rope, "routine": "cute_dsl"},
                               {"query": operand("idx_q", "iq"), "rotary": operand("idx_rope_cache", "rope"),
                                "weights": operand("idx_weights", "wk", columns=column_runs(ix.dim, ix.heads))},
                               {"iq": operand("idx_q_fp8", "iq_fp8"), "iw": operand("idx_weights_out", "iw")}, every))
            writes += ["idx_q_fp8", "idx_weights_out"]
        indexer, ix = "iq" in invocation.operands, a.indexer
        constants = {"has_indexer": indexer, "index_rope_interleave": ix.interleaved,
                     "idx_weights_softmax_scale": repr(ix.dim ** -0.5 if indexer else 0.0),
                     "idx_weights_head_scale": repr(ix.heads ** -0.5 if indexer else 0.0)}
        return (Launch(signature=Signature(FUSED_Q, Entry.PYTHON, writes=tuple(writes), constants=constants),
                       calls=tuple(calls)),)


@dataclass(frozen=True, kw_only=True)
class SparseMlaIndexer:
    """The indexer: each token's logits over its keys, and its top-k; for a row past top-k keys, the mask at its size
    class and the concentrator's settings, which are the selection the attention reads. The prefills first, in vLLM's
    launches of them (`prefill_chunks`), then the decodes. ``logits`` is the routine of `IndexerLogits_v1` that
    DeepGEMM's logits run on the card."""

    logits: str
    PINS: ClassVar[tuple[Pin, ...]] = (CANONICAL_DSA_TOPK,)

    def launches(self, invocation: Invocation, model: Model, configuration: Configuration) -> tuple[Launch, ...]:
        a = sparse_mla(model, invocation, configuration)
        ix = a.indexer
        attention, dense = attention_split(a, invocation, configuration)
        if dense and not attention.decode and invocation.layer != len(model.layers):
            return ()  # the dense prefill reads no selection; vLLM skips the indexer for it but on the draft layer
        rows = indexer_split(invocation, configuration)
        block = int(configuration.engine["block_size"])
        b = Builder()
        for requests, queries in prefill_chunks(rows, configuration):
            if not queries.start:
                b.add((_gather_keys(ix, block),))
            b.add(self._prefill(ix, rows, requests, queries))
        if rows.decode:
            ports = {t: ({"query": operand("q.0", "iq_fp8"), "weights": operand("weights", "iw"),
                          "keys": _paged(t, rows.keys[t], ix.dim, 0, ix.dim, "keys", "float8_e4m3fn"),
                          "scales": _paged(t, rows.keys[t], 1, block * ix.dim // 4, 1, "key_scales", "float32")},
                         _rows_of("return", "logits", t, 1, (0, rows.keys[t]))) for t in range(rows.decode)}
            max_model_len = int(configuration.engine["max_model_len"])
            b.add(self._scored(
                ix, rows, ports, Signature(PAGED_MQA_LOGITS, Entry.PYTHON, writes=(),
                                           constants={"clean_logits": False, "max_model_len": max_model_len}),
                Signature("verity_dsa_topk.persistent_topk.default", Entry.DISPATCHER, writes=("output",),
                          constants={"k": ix.topk, "max_seq_len": max_model_len}),
                {t: operand("output", "selection") for t in ports}, operand("lengths", "lengths")))
        return b.done()

    def _prefill(self, ix: Indexer, rows: Split, requests: range, queries: range) -> tuple[Launch, Launch]:
        """One of vLLM's launches of the prefills ``requests`` (`prefill_chunks`), over the query rows ``queries`` among
        theirs: it reads their keys where the chunk's first launch gathered them, request by request from the
        workspace's first row, and its query, weights, logits and selection are its own rows, counted from its first."""
        first = rows.decode + sum(s.length for s in rows.prefills[:requests.start])
        part = range(first + queries.start, first + queries.stop)
        gathered, t, at = {}, first, 0
        for s in rows.prefills[requests.start:requests.stop]:
            gathered.update(dict.fromkeys(range(t, t + s.length), at))
            t, at = t + s.length, at + s.start + s.length
        ports = {t: ({"query": _row("q.0", "iq_fp8", t - part.start, ix.heads, ix.dim),
                      "weights": _row("weights", "iw", t - part.start, ix.heads),
                      "keys": _rows_of("kv.0", "keys", gathered[t], rows.keys[t], ix.dim),
                      "scales": _rows_of("kv.1", "key_scales", gathered[t], rows.keys[t], None)},
                     _rows_of("return", "logits", t - part.start, 1, (gathered[t], rows.keys[t]))) for t in part}
        return self._scored(
            ix, rows, ports, Signature(MQA_LOGITS, Entry.PYTHON, writes=(), constants={"clean_logits": False}),
            Signature("verity_dsa_topk.top_k_per_row_prefill.default", Entry.DISPATCHER, writes=("indices",),
                      constants={"numRows": len(part), "topK": ix.topk},
                      strides={"stride0": ("logits", 0), "stride1": ("logits", 1)}),
            {t: _row("indices", "selection", t - part.start, ix.topk) for t in part},
            # the prefill's selector derives a row's length from its starts and ends: the plan's constant
            operand("lengths", "lengths", view=ViewRule.UNSTORED))

    def _scored(self, ix: Indexer, rows: Split, ports: Mapping[int, tuple[Mapping[str, Place], Argument]],
                logits: Signature, selector: Signature, selected: Mapping[int, Argument], length: Argument
                ) -> tuple[Launch, Launch]:
        """A logits launch and its selector: of each token of ``ports``, its logits from its input ports into its
        output's, and its selection into ``selected``'s place of the selector."""
        scores = Launch(signature=logits, calls=tuple(
            _call(index_ops.IndexerLogits, {"keys": rows.keys[t], "heads": ix.heads, "width": ix.dim, "routine": self.logits},
                  inputs, {"logits": out}, range(t, t + 1)) for t, (inputs, out) in ports.items()))
        calls: list[Call] = []
        for i, t in enumerate(ports):
            calls += _select(ix.topk, rows.keys[t], t, Wired(launch=0, calls=(i,), port="logits"),
                             Wired(launch=1, calls=(len(calls) + 1,), port="mask"), selected[t], length)
        return scores, Launch(signature=selector, calls=tuple(calls))


def _gather_keys(ix: Indexer, block: int) -> Launch:
    """A prefill chunk's copy of its requests' keys and scales out of the paged cache, request by request."""
    gathers = tuple(Gather(cache="kv_cache", into=into, table="block_table", starts="cu_seq_lens", start=start,
                           stride=stride) for into, start, stride in (("dst_k", 0, ix.dim),
                                                                      ("dst_scale", block * ix.dim, 4)))
    return Launch(signature=Signature(GATHER_KEYS, Entry.DISPATCHER, writes=("dst_k", "dst_scale")), calls=(),
                  copies=gathers)


def _paged(t: int, keys: int, width: int, start: int, stride: int, name: str, dtype: str) -> Argument:
    """The decode indexer's cache (bytes, `[blocks, slots, 1, row]`) at launch row ``t``'s first ``keys`` positions by
    its own row of the block table: in a block seen as ``dtype``, a slot's ``width`` elements from ``start + slot *
    stride``."""
    return Argument(argument="kv_cache", rows=(Window(start=(0, 0), size=(keys, width), order=(0, 1), repeat=1),),
                    view=Paged(slots="block_tables", dim=1, start=start, stride=stride, width=width, tables=(t,),
                               dtype=dtype), holds=Operand(name=name))


def _rows_of(argument: str, name: str, first: int, count: int, columns: int | tuple[int, int] | None) -> Argument:
    """Rows ``first`` to ``first + count`` of ``argument``, each of ``columns`` elements (a vector where None); with a
    pair (start, width), row ``first`` alone, its columns from start."""
    if isinstance(columns, tuple):
        box = Window(start=(first, columns[0]), size=(count, columns[1]), order=(0, 1), repeat=1)
    elif columns is None:
        box = Window(start=(first,), size=(count,), order=(0,), repeat=1)
    else:
        box = Window(start=(first, 0), size=(count, columns), order=(0, 1), repeat=1)
    return Argument(argument=argument, rows=(box,), view=ViewRule.ROW_MAJOR, holds=Operand(name=name))


def _row(argument: str, name: str, row: int, *shape: int) -> Argument:
    """Row ``row`` of ``argument``, a row of ``shape``."""
    box = Window(start=(row, *(0 for _ in shape)), size=(1, *shape), order=tuple(range(1 + len(shape))), repeat=1)
    return Argument(argument=argument, rows=(box,), view=ViewRule.ROW_MAJOR, holds=Operand(name=name))


def _topk(keys: int, k: int, output: str, counted: bool = False) -> dict[str, object]:
    return {"keys": keys, "k": k, "output": output, "counted": counted}


def _select(topk: int, keys: int, t: int, logits: Wired, mask: Wired, out: Argument, n: Argument) -> tuple[Call, ...]:
    """Token ``t``'s selection into its place ``out`` of the selector's output; a row past ``topk`` keys is also masked at its size
    class and its settings read from the mask, ``mask`` being where that call lands. The selectors read a row's first ``keys`` logits only: at a larger
    size class the mask counts them, and the scores past them are advice."""
    one = range(t, t + 1)

    def kept(name: str) -> Argument:
        # the selectors keep the mask and the settings read from it in no argument: their scratch is their own
        return operand(name, name, view=ViewRule.UNSTORED)
    if keys <= topk:
        return (_call(top_k.TopK, _topk(topk, topk, "short_row"), {"length": n}, {"indices": out}, one),)
    size = long_row_keys(keys, topk)
    masked = _call(top_k.TopK, _topk(size, topk, "mask"), {"x": logits},
                   {"mask": kept("mask")}, one) if keys == size else \
        _call(top_k.TopK, _topk(size, topk, "mask", counted=True), {"x": replace(logits, rest=Advice()), "x_length": n},
              {"mask": kept("mask")}, one)
    return (_call(top_k.TopK, _topk(keys, topk, "row"), {"x": logits},
                  {"indices": replace(out, holds=Operand(name="indices"))}, one),
            masked,
            _call(gather.GatherSettings, {"size": size, "k": topk}, {"mask": mask},
                  {"settings": kept("selection")}, one))


@dataclass(frozen=True, kw_only=True)
class SparseMla:
    """The attention: TRT-LLM-gen's sparse MLA of the decode rows over the keys the indexer selects, then the value
    absorption; or a dense prefill's rotation of the query's rope part, the key and value projection and TRT-LLM-gen's
    ragged MHA over the parts vLLM joins. ``batched`` is the value absorption, ``kv_dot`` the e4m3 tensor-core step,
    ``linear`` the kv_b projection's kernel and ``dot`` the ragged MHA's bf16 step."""

    batched: BatchedLinear
    kv_dot: FunctionDefinition
    linear: Kernel
    dot: FunctionDefinition

    def launches(self, invocation: Invocation, model: Model, configuration: Configuration) -> tuple[Launch, ...]:
        a = sparse_mla(model, invocation, configuration)
        rows, dense = attention_split(a, invocation, configuration)
        if dense and rows.decode:
            raise Refused("kernel-missing", f"layer {invocation.layer}: decodes beside a dense prefill quantize the query at a "
                                       "static scale no region names")
        if dense:
            return self._dense(a, invocation, model, configuration)
        if invocation.selected:
            if len(invocation.selected) != len(rows.keys) or rows.prefills:
                raise Refused("kernel-missing", f"layer {invocation.layer}: an earlier pass's selection for "
                                                f"{len(invocation.selected)} of {len(rows.keys)} decode rows")
            rows = replace(rows, keys=invocation.selected)
        b = Builder()
        b.add((to_slots(a, invocation, configuration),))
        attended = b.add((self._sparse(a, configuration, rows, range(len(rows.keys))),))
        uv = self.batched.launches(replace(invocation, features=(a.heads * a.kv_latent, a.heads * a.v_head)), model,
                                   configuration)
        b.add(relabel(uv, "", {"x": "attended", "y": "o"}), {"x": attended["out"]})
        return b.done()

    def _dense(self, a: SparseMLA, invocation: Invocation, model: Model, configuration: Configuration) -> tuple[Launch, ...]:
        """The step's prefills, every row of it, without context: each row's heads over its request's rows up to it, its
        query's rope part rotated at its position, its keys' rope parts the latent's and their no-rope parts and values
        the kv_b projection's."""
        if any(s.start for s in invocation.spans):
            raise Refused("kernel-missing", f"layer {invocation.layer}: a dense prefill with context, which vLLM reads back "
                                       "from the fp8 cache and merges, and no plan of this kernel computes")
        n, NH, DN, DR, DV = tokens(invocation), a.heads, a.nope, a.rope, a.v_head
        every = range(n)
        rotate = Launch(signature=rotary(DR, False, ("query",)), calls=(
            _call(rope.RotaryEmbedding, rope.launch(routine="vllm", heads=NH, head_dim=DR, rotary_dim=DR, is_neox=False),
                  {"x": operand("query", "q", view=STRIDED, columns=column_runs(DN, DR, DN + DR, NH)),
                   "cos_sin": operand("cos_sin_cache", "rope")},
                  {"out": operand("query", "q_pe", view=STRIDED)}, every),))
        join = Launch(signature=Signature("aten.cat.default", Entry.DISPATCHER, writes=(), constants={"dim": -1}), calls=())
        kv = relabel(self.linear.launches(replace(invocation, launch_tokens=n, features=(a.kv_latent, NH * (DN + DV))),
                                          model, configuration), "kv_b_proj.", {"x": "latent", "y": "kvb"})
        kv = tuple(shifted(_columns(k, "latent", column_runs(0, a.kv_latent)), 2) for k in kv)
        projected, calls = 1 + len(kv), []
        for s, first in zip(invocation.spans, _firsts(invocation.spans)):
            for i in range(s.length):
                t, keys = first + i, range(first, first + i + 1)
                kvb = {"launch": projected, "calls": (0,), "port": "out", "rows": keys}
                calls.append(_call(
                    mha_prefill.MultiHeadAttentionPrefill,
                    mha_prefill.launch(masked=False, separate_rope=True, start=0, position=i, heads=NH, nope=DN, rope=DR, value=DV,
                                       tile=TILE_KV, step=self.dot, scale=a.scale),
                    {"query_nope": replace(operand("tensors.0", "q", view=STRIDED, columns=column_runs(0, DN, DN + DR, NH)),
                                           launch=1),
                     "query_rope": Wired(launch=0, calls=(0,), port="out", rows=range(t, t + 1)),
                     "key_nope": Wired(**kvb, columns=column_runs(0, DN, DN + DV, NH)),
                     "key_rope": Argument(argument="key", rows=(Window(start=(first, 0, DN), size=(i + 1, 1, DR), order=(0, 1, 2),
                                                                     repeat=1),),
                                        view=ViewRule.ROW_MAJOR, holds=Operand(name="k_pe")),
                     "value": Wired(**kvb, columns=column_runs(DN, DV, DN + DV, NH))},
                    {"out": operand("out", "o")}, range(t, t + 1)))
        longest = max(s.length for s in invocation.spans)
        ragged = Launch(signature=Signature("flashinfer.prefill.trtllm_ragged_attention_deepseek", Entry.PYTHON, writes=("out",),
                                            constants=ragged_constants(len(invocation.spans), longest, a.scale)),
                        calls=tuple(calls))
        return (rotate, join, *kv, ragged)

    def _sparse(self, a: SparseMLA, configuration: Configuration, rows: Split, sparse: range) -> Launch:
        topk, latent = a.indexer.topk, a.kv_latent + a.rope
        attends = sparse_attention.launch("trtllm", "e4m3", [rows.keys[t] for t in sparse], configuration.card.sms, a.heads, topk,
                                          a.rope, a.kv_latent, a.scale, self.kv_dot, output_scale=K_SCALE)
        calls: list[Call] = []
        for t, attend in zip(sparse, attends):
            keys, one = rows.keys[t], range(t, t + 1)
            kv: Argument | Wired = operand("kv_cache", "kv", WHOLE, UNLOCATED) if keys > topk else _selected(t, keys, latent)
            if keys > topk:
                size = long_row_keys(keys, topk)
                sw = operand("block_tables", "selection")
                gathered = {"rows": keys, "size": size, "k": topk, "width": latent, "word_bits": CACHE_BITS, "network": "butterfly"}
                calls.append(_call(gather.GatherRows, gathered,
                                   {"settings": sw, "x": kv, "x_pad": Advice()},  # the counted mask selects no pad row
                                   {"rows": operand("kv_cache", "gathered", WHOLE, UNLOCATED)}, one) if keys < size else
                             _call(gather.GatherRows, gathered,
                                   {"settings": sw, "x": kv}, {"rows": operand("kv_cache", "gathered", WHOLE, UNLOCATED)}, one))
                kv = Wired(launch=0, calls=(len(calls) - 1,), port="rows")
            calls.append(_call(sparse_attention.SparseMlaAttention, attend,
                               {"query_latent": _cut(operand("query", "mq", columns=column_runs(0, a.kv_latent, latent, a.heads))),
                                "query_rope": _cut(operand("query", "mq", columns=column_runs(a.kv_latent, a.rope, latent, a.heads))),
                                "rows": kv},
                               {"out": operand("return", "attended")}, one))
        return Launch(signature=Signature("flashinfer.decode.trtllm_batch_decode_with_kv_cache_mla", Entry.PYTHON, writes=(),
                                     scratch=("workspace_buffer",), constants=sparse_constants(a)), calls=tuple(calls))


FLASHINFER_DEFAULTS: Mapping[str, int | bool | str] = {
    "backend": "auto", "cute_dsl_impl": "auto", "kv_scale_format": "auto", "cp_rank": 0, "cp_world": 1,
    "enable_dcp": False, "is_var_seq": True, "uses_shared_paged_kv_idx": True}
"""The arguments of the build's FlashInfer `trtllm_batch_decode_with_kv_cache_mla` that vLLM leaves at their
defaults."""


def sparse_constants(a: SparseMLA) -> dict[str, int | bool | str]:
    """What vLLM's FlashInfer sparse MLA backend passes the attention: a page table as wide as the top-k, the fp8
    query's and cache's scales folded into the two scales, no log-sum-exp at one context-parallel rank."""
    return {**FLASHINFER_DEFAULTS, "qk_nope_head_dim": a.nope, "kv_lora_rank": a.kv_latent, "qk_rope_head_dim": a.rope,
            "max_seq_len": a.indexer.topk, "sparse_mla_top_k": a.indexer.topk, "return_lse": False,
            "bmm1_scale": repr(float(a.scale * Q_SCALE * K_SCALE)), "bmm2_scale": repr(float(K_SCALE))}


def to_slots(a: SparseMLA, invocation: Invocation, configuration: Configuration) -> Launch:
    """The sparse backend's map of each token's selected keys to the cache slots its request's block table holds them
    at, compacted to the front with their count: the attention's paging, a launch of no call, whose circuit reads the
    keys by the selection itself. One tile a row, the top-k a power of two; the cache a block's rows apart."""
    block, topk = int(configuration.engine["block_size"]), a.indexer.topk
    if topk & (topk - 1):
        raise Refused("kernel-missing", f"layer {invocation.layer}: a top-k of {topk}, which vLLM maps in tiles")
    align = 128 // math.gcd(128, block)
    width = ceil_div(ceil_div(int(configuration.engine["max_model_len"]), block), align) * align
    return Launch(signature=Signature(TO_SLOTS, Entry.TRITON, writes=("out_ptr", "valid_count_ptr"), warps=8,
                                      grid=(tokens(invocation), 1), constants={
        "BLOCK_N": topk, "BLOCK_SIZE": block, "BLOCK_STRIDE_ROWS": block, "COMPACT_TO_FRONT": True, "COUNT_VALID": True,
        "DCP_INTERLEAVE": 1, "DCP_RANK": 0, "DCP_SIZE": 1, "HAS_PREFILL": False, "SINGLE_TILE": True,
        "bt_stride0": width, "bt_stride1": 1, "max_num_blocks_per_req": width, "out_stride0": topk, "out_stride1": 1,
        "ti_stride0": topk, "ti_stride1": 1}), calls=())


def _firsts(spans: tuple[Span, ...]) -> list[int]:
    """Each span's first row of the launch."""
    out, row = [], 0
    for s in spans:
        out.append(row)
        row += s.length
    return out


def _columns(launch: Launch, operand_name: str, cut: Columns) -> Launch:
    """``launch`` with every port holding the operand ``operand_name`` reading its columns ``cut``."""
    def at(v: Place) -> Place:
        if isinstance(v, Argument) and isinstance(v.holds, Operand) and v.holds.name == operand_name:
            return replace(v, holds=replace(v.holds, columns=cut))
        return v
    return replace(launch, calls=tuple(replace(c, inputs={n: at(v) for n, v in c.inputs.items()}) for c in launch.calls))
