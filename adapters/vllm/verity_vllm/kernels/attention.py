"""The attention kernels: grouped-query attention's rotation; and the sparse latent attention kernels on the fp8
latent cache: the cache write, the indexer's keys, the query's absorption and rope, the indexer, and the attention with
its dense prefills."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import ClassVar

from op_circuits.registry import dsa, dsa_ds_mla, dsa_e4m3, dsa_norm, dsa_topk_mask, fp8_static, ragged_mha_trtllm
from op_circuits.registry.boolean_rope import RoPE, RoPEHeadGptJV2
from op_circuits.registry.sparse_mla_trtllm import SparseMlaE4m3Trtllm, ctas_kv
from verity.circuits.defs import FunctionDefinition

from ..advice import Span
from ..configuration import Configuration
from ..errors import Refused
from ..model.describe import Attention, Model, SparseMLA
from ..model.weights import ceil_div
from ..pins import CANONICAL_DSA_TOPK, Pin
from .kernel import (
    Advice,
    Argument,
    Builder,
    Call,
    Entry,
    Kernel,
    Launch,
    Paged,
    Place,
    Rows,
    Invocation,
    Signature,
    ViewRule,
    Wired,
    column_runs,
    layer,
    relabel,
    tokens,
)
from .single_launch import operand, parameter

Q_SCALE = 1.0
"""The query's quantization scale over the fp8 latent cache."""
K_SCALE = 1.0
"""vLLM's k_scale of an MLA layer, which no checkpoint sets: the fp8 cache's output scale."""
CACHE_BITS = 8
TILE_KV = 128
"""The TRT-LLM-gen kernels' key tile."""
MAX_LOGITS_MB = "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB"
MAX_LOGITS = 512 * 1024 * 1024 // 4
"""vLLM's indexer logits budget in f32 words: `MAX_LOGITS_MB` unset, 512 MiB."""
INDEXER_KV_BLOCKS = (64,)
"""The KV block sizes vLLM's sparse indexer backend takes on CUDA (`DeepseekV32IndexerBackend`): a configuration of a
model with an indexer states one of them as its engine's `block_size`, or the engine finds no common block size."""
ROTARY = "_C.rotary_embedding.default"
NORM_ROPE = "vllm.models.deepseek_v32.common.kernels._fused_norm_rope_kernel"
FUSED_Q = "vllm.models.deepseek_v32.nvidia.ops.fused_q_cutedsl.fused_q_cutedsl"

TOKEN, WHOLE = Rows.PER_TOKEN, Rows.WHOLE
UNLOCATED = ViewRule.UNLOCATED
SLOTS = "slot_mapping_ptr"


def _slot_rows(width: int) -> Paged:
    """A cache whose slots hold ``width`` elements each from a block's first, written at the fused norm-rope kernel's
    slot mapping: its ``slot_idx // block_size`` block at ``slot_idx % block_size`` entries."""
    return Paged(slots=SLOTS, dim=1, start=0, stride=width, width=width, tables=())


def _call(definition: FunctionDefinition, statics: dict[str, object], inputs: Mapping[str, Place],
          outputs: dict[str, Argument], rows: range | None) -> Call:
    return Call(definition=definition, statics=statics, inputs=inputs, outputs=outputs, rows=rows)


def long_row_keys(keys: int, topk: int) -> int:
    """The size class a row of more than ``topk`` keys is selected over: its keys rounded up to a multiple of ``topk``."""
    return ceil_div(keys, topk) * topk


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
        return (Launch(signature=Signature(ROTARY, Entry.DISPATCHER, writes=("query", "key")), calls=tuple(
            _call(RoPE, {"NHEADS": heads, "D": a.head_dim}, {"x": operand(argument, name), "cs": cs},
                  {"out": operand(argument, name)}, every)
            for argument, name, heads in (("query", "q", a.heads), ("key", "k", a.kv_heads)))),)


def sparse_mla(model: Model, invocation: Invocation, configuration: Configuration) -> SparseMLA:
    attention = layer(model, invocation.layer).attention
    if not isinstance(attention, SparseMLA):
        raise Refused("kernel-missing", f"layer {invocation.layer} is not sparse MLA")
    if configuration.kv_cache_dtype != "fp8":
        raise Refused("kernel-missing", f"sparse MLA over a {configuration.kv_cache_dtype} latent cache")
    return attention


@dataclass(frozen=True, kw_only=True)
class Split:
    """A pass's tokens as sparse MLA splits them: ``keys`` each token's key count, the first ``sparse`` of them read
    through the indexer's selection and the rest prefills, ``prefills``, run densely."""

    keys: tuple[int, ...]
    sparse: int
    prefills: tuple[Span, ...]


def split(invocation: Invocation, configuration: Configuration, topk: int) -> Split:
    """vLLM runs a step's decodes first and a prefill (a span longer than a decode's drafted rows plus one) densely
    where every prefill row has at most ``topk`` keys; refused for a prefill before a decode."""
    widest = 1 + (configuration.drafting.tokens if configuration.drafting else 0)
    keys = tuple(s.start + i + 1 for s in invocation.spans for i in range(s.length))
    long = [i for i, s in enumerate(invocation.spans) if s.length > widest]
    if long and any(s.length <= widest for s in invocation.spans[long[0]:]):
        raise Refused("kernel-missing", f"step at layer {invocation.layer}: a prefill before a decode in the batch's order")
    prefills = tuple(invocation.spans[i] for i in long)
    if prefills and max(s.start + s.length for s in prefills) <= topk:
        return Split(keys=keys, sparse=len(keys) - sum(s.length for s in prefills), prefills=prefills)
    return Split(keys=keys, sparse=len(keys), prefills=())


@dataclass(frozen=True, kw_only=True)
class NormRope:
    """The fused norm-and-rope launch: the query latent's norm, the key latent's norm and rope into the fp8 cache, and,
    where the operation has the indexer's keys, the indexer key's norm, rope and quantization into its cache."""

    def launches(self, invocation: Invocation, model: Model, configuration: Configuration) -> tuple[Launch, ...]:
        a = sparse_mla(model, invocation, configuration)
        every, ql, w = range(tokens(invocation)), a.q_latent, a.kv_latent + a.rope
        calls = [_call(dsa_norm.DsaRMSNorm, {"N": ql, "EPS": model.eps},
                       {"x": operand("q_c_ptr", "qkv", columns=column_runs(0, ql)), "w": parameter("q_rms_norm_w_ptr", "q_a_layernorm.weight")},
                       {"out": operand("q_c_out_ptr", "qa")}, every),
                 _call(dsa_ds_mla.DsaLatentRowFp8, {"KVL": a.kv_latent, "R": a.rope, "EPS": model.eps},
                       {"kv": operand("kv_ptr", "qkv", columns=column_runs(ql, w)), "w": parameter("kv_rms_norm_w_ptr", "kv_a_layernorm.weight"),
                        "cs": operand("kpe_rope_cos_sin_cache_ptr", "rope"), "scale": parameter("mla_k_scale_ptr", "_k_scale")},
                       {"latent": operand("kv_out_ptr", "latent"), "cache": operand("mla_cache_ptr", "kv", TOKEN, _slot_rows(w))}, every)]
        writes = ["q_c_out_ptr", "kv_out_ptr", "kpe_out_ptr", "mla_cache_ptr"]
        if "wk" in invocation.operands:
            ix = a.indexer
            calls.append(_call(dsa.DsaIndexerKRow, {"D": ix.dim, "ROPE": a.rope, "EPS": ix.eps},
                               {"k": operand("index_k_ptr", "wk", columns=column_runs(0, ix.dim)),
                                "w": parameter("index_k_layer_norm_w_ptr", "indexer.k_norm.weight"),
                                "b": parameter("index_k_layer_norm_bias_ptr", "indexer.k_norm.bias"),
                                "cs": operand("index_k_rope_cos_sin_cache_ptr", "rope")},
                               {"k": operand("indexer_cache_ptr", "keys", TOKEN, _slot_rows(ix.dim)),
                                "ks": operand("indexer_cache_scale_ptr", "key_scales", TOKEN, UNLOCATED)}, every))
            writes += ["indexer_cache_ptr", "indexer_cache_scale_ptr"]
        return (Launch(signature=Signature(NORM_ROPE, Entry.TRITON, writes=tuple(writes), grid=(invocation.launch_tokens, 4), warps=4,
                                      constants={"INDEX_ROPE_INTERLEAVE": a.indexer.interleaved}), calls=tuple(calls)),)


@dataclass(frozen=True, kw_only=True)
class BatchedLinear:
    """`aten.bmm` of each token's heads against the latent absorption ``parameter``, ``dot`` the tensor-core step."""

    batched: FunctionDefinition
    dot: FunctionDefinition
    parameter: str

    def launches(self, invocation: Invocation, model: Model, configuration: Configuration) -> tuple[Launch, ...]:
        heads = sparse_mla(model, invocation, configuration).heads
        k, n = invocation.features
        return (Launch(signature=Signature("aten.bmm.default", Entry.DISPATCHER, writes=()), calls=(
            _call(self.batched, {"B": heads, "K": k // heads, "N": n // heads, "DOT": self.dot},
                  {"x": operand("self", "x"), "w": parameter("mat2", self.parameter)}, {"out": operand("return", "y")},
                  range(tokens(invocation))),)),)


@dataclass(frozen=True, kw_only=True)
class FusedQ:
    """The fused query launch: the absorbed query's rope and fp8 quantization and, where the operation has the
    indexer's query, the indexer query's rope and quantization and its head weights."""

    def launches(self, invocation: Invocation, model: Model, configuration: Configuration) -> tuple[Launch, ...]:
        a = sparse_mla(model, invocation, configuration)
        every, d = range(tokens(invocation)), a.nope + a.rope
        calls = [_call(dsa_e4m3.DsaMqaQCuteDsl, {"NH": a.heads, "NOPE": a.kv_latent, "R": a.rope, "SCALE": Q_SCALE},
                       {"x": operand("ql_nope", "ql"), "pe": operand("q_pe", "q", columns=column_runs(a.nope, a.rope, d, a.heads)),
                        "cs": operand("rope_cache", "rope")}, {"q": operand("mqa_output", "mq")}, every)]
        writes = ["mqa_output"]
        if "iq" in invocation.operands:
            ix = a.indexer
            calls.append(_call(dsa_e4m3.DsaIndexerQCuteDsl, {"H": ix.heads, "D": ix.dim, "ROPE": a.rope},
                               {"q": operand("idx_q", "iq"), "cs": operand("idx_rope_cache", "rope"),
                                "w": operand("idx_weights", "wk", columns=column_runs(ix.dim, ix.heads))},
                               {"iq": operand("idx_q_fp8", "iq_fp8"), "iw": operand("idx_weights_out", "iw")}, every))
            writes += ["idx_q_fp8", "idx_weights_out"]
        return (Launch(signature=Signature(FUSED_Q, Entry.PYTHON, writes=tuple(writes)), calls=tuple(calls)),)


@dataclass(frozen=True, kw_only=True)
class SparseMlaIndexer:
    """The indexer: each token's logits over its keys, and its top-k; for a row past top-k keys, the mask at its size
    class and the concentrator's settings, which are the selection the attention reads. ``logits`` is the library's
    DeepGEMM logits Definition for the card."""

    logits: FunctionDefinition
    PINS: ClassVar[tuple[Pin, ...]] = (CANONICAL_DSA_TOPK,)

    def launches(self, invocation: Invocation, model: Model, configuration: Configuration) -> tuple[Launch, ...]:
        if MAX_LOGITS_MB in configuration.environment:
            raise Refused("kernel-missing", f"layer {invocation.layer}: {MAX_LOGITS_MB} is set; the plan splits at its default")
        a = sparse_mla(model, invocation, configuration)
        ix = a.indexer
        rows = split(invocation, configuration, ix.topk)
        b = Builder()
        decode, prefill = range(rows.sparse), range(rows.sparse, len(rows.keys))
        for part, (logits, topk) in ((prefill, ("vllm.utils.deep_gemm.fp8_fp4_mqa_logits", "top_k_per_row_prefill")),
                                     (decode, ("vllm.utils.deep_gemm.fp8_fp4_paged_mqa_logits", "persistent_topk"))):
            if not part:
                continue
            if part is prefill and sum(rows.keys[t] for t in part) > MAX_LOGITS:
                raise Refused("kernel-missing", f"layer {invocation.layer}: prefill logits past one launch's budget")
            scores = Launch(signature=Signature(logits, Entry.PYTHON, writes=("logits",)), calls=tuple(
                _call(self.logits, {"N": rows.keys[t], "H": ix.heads, "D": ix.dim},
                      {"q": operand("q_fp8", "iq_fp8"), "w": operand("weights", "iw"), "k": operand("kv_cache", "keys", WHOLE, UNLOCATED),
                       "ks": operand("kv_cache_scales", "key_scales", WHOLE, UNLOCATED)},
                      {"logits": operand("logits", "logits")}, range(t, t + 1)) for t in part))
            calls: list[Call] = []
            for i, t in enumerate(part):
                calls += _select(ix.topk, rows.keys[t], t, Wired(launch=0, calls=(i,), port="logits"),
                                 Wired(launch=1, calls=(len(calls) + 1,), port="mask"))
            b.add((scores, Launch(signature=Signature(f"verity_dsa_topk.{topk}.default", Entry.DISPATCHER, writes=("indices",)),
                                  calls=tuple(calls))))
        return b.done()


def _select(topk: int, keys: int, t: int, logits: Wired, mask: Wired) -> tuple[Call, ...]:
    """Token ``t``'s selection; a row past ``topk`` keys is also masked at its size class and its settings read from
    the mask, ``mask`` being where that call lands. The selectors read a row's first ``keys`` logits only: at a larger
    size class the mask counts them, and the scores past them are advice."""
    one, n = range(t, t + 1), operand("lengths", "lengths")
    if keys <= topk:
        return (_call(dsa.DsaTopKShortRow, {"TOPK": topk}, {"len": n}, {"indices": operand("indices", "selection")}, one),)
    size = long_row_keys(keys, topk)
    masked = _call(dsa_topk_mask.DsaTopKMask, {"N": size, "TOPK": topk}, {"scores": logits},
                   {"mask": operand("workspace", "mask")}, one) if keys == size else \
        _call(dsa_topk_mask.DsaTopKMaskCounted, {"N": size, "TOPK": topk}, {"scores": replace(logits, rest=Advice()), "n": n},
              {"mask": operand("workspace", "mask")}, one)
    return (_call(dsa_topk_mask.DsaTopKRow, {"N": keys, "TOPK": topk}, {"scores": logits},
                  {"indices": operand("indices", "indices")}, one),
            masked,
            _call(dsa_topk_mask.DsaButterflySettings, {"N": size, "K": topk}, {"mask": mask},
                  {"settings": operand("workspace", "selection")}, one))


@dataclass(frozen=True, kw_only=True)
class RaggedAttention:
    """TRT-LLM-gen's ragged MHA of each prefill row over its own prompt's rows up to it, with ``dot`` the tensor-core
    step; a prefill with context also reads its earlier rows back from the fp8 cache."""

    dot: FunctionDefinition

    def launches(self, invocation: Invocation, model: Model, configuration: Configuration) -> tuple[Launch, ...]:
        a = sparse_mla(model, invocation, configuration)
        heads = {"NH": a.heads, "DN": a.nope, "DR": a.rope, "DV": a.v_head, "BN": TILE_KV, "DOT": self.dot, "SCALE": a.scale}
        calls, row = [], 0
        for s in invocation.spans:
            for i in range(s.length):
                one, ins = range(row, row + 1), {"q": operand("query", "qr"), "k": operand("key", "kvb"), "v": operand("value", "kvb")}
                if s.start:
                    calls.append(_call(ragged_mha_trtllm.RaggedMhaContextTrtllm, {"C": s.start, "T": i + 1, **heads},
                                       {**ins, "kc": operand("key_context", "kc"), "vc": operand("value_context", "kc")},
                                       {"out": operand("out", "o")}, one))
                else:
                    calls.append(_call(ragged_mha_trtllm.RaggedMhaTrtllm, {"T": i + 1, **heads, "LSE": False}, ins,
                                       {"out": operand("out", "o")}, one))
                row += 1
        return (Launch(signature=Signature("flashinfer.prefill.trtllm_ragged_attention_deepseek", Entry.PYTHON, writes=("out",),
                                      constants={"bmm2_scale": 1, "o_sf_scale": 1, "window_left": -1}),
                       calls=tuple(calls)),)


@dataclass(frozen=True, kw_only=True)
class SparseMla:
    """The attention: TRT-LLM-gen's sparse MLA of the decode rows over the keys the indexer selects, then the value
    absorption; a dense prefill's rope, key and value projection and ragged MHA. ``linear`` is the kv_b projection's
    kernel, ``batched`` the value absorption, ``kv_dot`` the e4m3 tensor-core step."""

    linear: Kernel
    batched: BatchedLinear
    kv_dot: FunctionDefinition
    ragged: RaggedAttention

    def launches(self, invocation: Invocation, model: Model, configuration: Configuration) -> tuple[Launch, ...]:
        a = sparse_mla(model, invocation, configuration)
        rows = split(invocation, configuration, a.indexer.topk)
        sparse, dense = range(rows.sparse), range(rows.sparse, len(rows.keys))
        if sparse and dense:
            raise Refused("kernel-missing", f"layer {invocation.layer}: decodes beside a dense prefill quantize the query at a "
                                       "static scale no region names")
        b = Builder()
        if sparse:
            attended = b.add((self._sparse(a, configuration, rows, sparse),))
            uv = self.batched.launches(replace(invocation, features=(a.heads * a.kv_latent, a.heads * a.v_head)), model,
                                       configuration)
            b.add(relabel(uv, "", {"x": "attended", "y": "o"}), {"x": attended["out"]})
        if dense:
            n, latent = len(rows.keys), a.kv_latent + a.rope
            dense_shape = replace(invocation, spans=rows.prefills)
            rot = b.add((Launch(signature=Signature(ROTARY, Entry.DISPATCHER, writes=("query",)), calls=(
                _call(RoPEHeadGptJV2, {"D": a.rope}, {"x": operand("query", "q"), "cs": operand("cos_sin_cache", "rope")},
                      {"out": operand("query", "qr")}, range(n * a.heads)),)),))
            kv = self.linear.launches(replace(dense_shape, features=(a.kv_latent, a.heads * (a.nope + a.v_head))),
                                      model, configuration)
            kvb = b.add(relabel(kv, "kv_b_proj.", {"x": "latent", "y": "kvb"}))
            wires = {"q": rot["out"], "k": kvb["out"], "v": kvb["out"]}
            if any(s.start for s in rows.prefills):
                dq = b.add((Launch(signature=Signature("_C_cache_ops.gather_and_maybe_dequant_cache.default",
                                                  Entry.DISPATCHER, writes=("dst",)), calls=(
                    _call(fp8_static.Fp8KvDequantRow, {"N": latent}, {"cache": operand("src_cache", "kv", WHOLE, UNLOCATED),
                                                                    "scale": parameter("scale", "_k_scale")},
                          {"row": operand("dst", "kc")}, range(sum(s.start for s in rows.prefills))),)),))
                wires |= {"kc": dq["row"], "vc": dq["row"]}
            b.add(self.ragged.launches(dense_shape, model, configuration), wires)
        return b.done()

    def _sparse(self, a: SparseMLA, configuration: Configuration, rows: Split, sparse: range) -> Launch:
        topk, latent = a.indexer.topk, a.kv_latent + a.rope
        ns = ctas_kv(len(sparse), sms=configuration.card.sms, heads=a.heads, max_seq_len=topk, top_k=topk,
                     dim_v=a.kv_latent)
        calls: list[Call] = []
        for t in sparse:
            keys, one = rows.keys[t], range(t, t + 1)
            kv: Argument | Wired = operand("kv_cache", "kv", WHOLE, UNLOCATED)
            if keys > topk:
                size = long_row_keys(keys, topk)
                sw = operand("block_tables", "selection")
                calls.append(_call(dsa_topk_mask.DsaButterflyRowsPad, {"T": keys, "N": size, "K": topk, "W": latent,
                                                                       "E": CACHE_BITS},
                                   {"sw": sw, "rows": kv, "pad": Advice()},  # the counted mask selects no pad row
                                   {"rows": operand("kv_cache", "gathered", WHOLE, UNLOCATED)}, one) if keys < size else
                             _call(dsa_topk_mask.DsaButterflyRows, {"N": size, "K": topk, "W": latent, "E": CACHE_BITS},
                                   {"sw": sw, "rows": kv}, {"rows": operand("kv_cache", "gathered", WHOLE, UNLOCATED)}, one))
                kv = Wired(launch=0, calls=(len(calls) - 1,), port="rows")
            calls.append(_call(SparseMlaE4m3Trtllm, {"T": min(keys, topk), "NS": ns, "NH": a.heads, "DR": a.rope,
                                                     "DV": a.kv_latent, "BN": TILE_KV, "DOT": self.kv_dot,
                                                     "SCALE": a.scale, "OSCALE": K_SCALE},
                               {"q_nope": operand("query", "mq", columns=column_runs(0, a.kv_latent, latent, a.heads)),
                                "q_rope": operand("query", "mq", columns=column_runs(a.kv_latent, a.rope, latent, a.heads)),
                                "kv": kv},
                               {"out": operand("out", "attended")}, one))
        return Launch(signature=Signature("flashinfer.decode.trtllm_batch_decode_with_kv_cache_mla", Entry.PYTHON, writes=("out",),
                                     scratch=("workspace_buffer",)), calls=tuple(calls))
