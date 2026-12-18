"""The attention kernels that make several launches: sparse MLA with its indexer, and the ragged attention of its dense
prefills."""

from __future__ import annotations

from dataclasses import dataclass, replace

from op_circuits.registry import dsa, dsa_ds_mla, dsa_e4m3, dsa_norm, dsa_topk_mask, fp8_static, ragged_mha_trtllm
from op_circuits.registry.boolean_rope import RoPEHeadGptJV2
from op_circuits.registry.sparse_mla_trtllm import SparseMlaE4m3Trtllm, ctas_kv
from verity.circuits.defs import FunctionDefinition

from ..advice import Span
from ..configuration import Configuration
from ..errors import Refused
from ..model.describe import Model, SparseMLA
from .kernel import (
    Arg,
    Builder,
    Call,
    Canonical,
    Entry,
    GridRule,
    Kernel,
    Launch,
    Rows,
    Shape,
    Signature,
    ViewRule,
    Wired,
    cut,
    layer,
)

Q_SCALE = 1.0
"""The query's quantization scale over the fp8 latent cache."""
K_SCALE = 1.0
"""vLLM's k_scale of an MLA layer, which no checkpoint sets: the fp8 cache's output scale."""
CACHE_BITS = 8
TILE_KV = 128
"""The TRT-LLM-gen kernels' key tile."""
MAX_LOGITS = 512 * 1024 * 1024 // 4
"""vLLM's indexer logits budget in f32 words (`VLLM_SPARSE_INDEXER_MAX_LOGITS_MB`, 512 MiB by default)."""
TOPK_PIN = "canonical-dsa-topk"
"""The serving pin that replaces vLLM's top-k selectors, which place a row past top-k keys by atomics, with selectors
that write its top-k set in ascending index order."""

TOKEN, SHARED, WHOLE = Rows.PER_TOKEN, Rows.SHARED, Rows.WHOLE
ROW, FLAT, PAGED = ViewRule.ROW_MAJOR, ViewRule.CONTIGUOUS, ViewRule.PAGED


def _sig(symbol: str, entry: Entry, writes: tuple[str, ...], *, constants: dict[str, int | bool | str] | None = None,
         warps: int | None = None, scratch: tuple[str, ...] = (), order: Canonical | None = None) -> Signature:
    return Signature(symbol=symbol, entry=entry, constants=constants or {}, warps=warps, grid=GridRule.TOKENS,
                     writes=writes, scratch=scratch, hardware_order=order)


def _a(argument: str, rows: Rows = TOKEN, view: ViewRule = ROW) -> Arg:
    return Arg(argument=argument, rows=rows, view=view)


def _call(definition: FunctionDefinition, statics: dict[str, object], inputs: dict[str, Arg | Wired],
          outputs: dict[str, Arg], rows: range | None) -> Call:
    return Call(definition=definition, statics=statics, inputs=inputs, outputs=outputs, rows=rows)


def long_row_keys(keys: int, topk: int) -> int:
    """The size class a row of more than ``topk`` keys is selected over: its keys rounded up to a multiple of ``topk``."""
    return -(-keys // topk) * topk


def sparse_mla(model: Model, shape: Shape) -> SparseMLA:
    attention = layer(model, shape).attention
    if not isinstance(attention, SparseMLA):
        raise Refused("no-kernel", f"layer {shape.layer} is not sparse MLA")
    return attention


@dataclass(frozen=True, kw_only=True)
class Rows_:
    """A pass's tokens as sparse MLA splits them: ``keys`` each token's key count, the first ``sparse`` of them read
    through the indexer's selection and the rest, ``dense``, prefills whose rows all fit in top-k keys."""

    keys: tuple[int, ...]
    sparse: int
    prefills: tuple[Span, ...]


def split(shape: Shape, configuration: Configuration, topk: int) -> Rows_:
    """vLLM runs a step's decodes first and a prefill (a span longer than a decode's drafted rows plus one) densely
    where every prefill row has at most ``topk`` keys; refused for a prefill before a decode."""
    widest = 1 + (configuration.drafting.tokens if configuration.drafting else 0)
    keys = tuple(s.start + i + 1 for s in shape.spans for i in range(s.length))
    long = [i for i, s in enumerate(shape.spans) if s.length > widest]
    if long and any(s.length <= widest for s in shape.spans[long[0]:]):
        raise Refused("no-kernel", f"step at layer {shape.layer}: a prefill before a decode in the batch's order")
    prefills = tuple(shape.spans[i] for i in long)
    if prefills and max(s.start + s.length for s in prefills) <= topk:
        return Rows_(keys=keys, sparse=len(keys) - sum(s.length for s in prefills), prefills=prefills)
    return Rows_(keys=keys, sparse=len(keys), prefills=())


@dataclass(frozen=True, kw_only=True)
class SparseMlaIndexer:
    """The indexer's logits of each token over its keys and its top-k, from the indexer's query, weights and key cache;
    a row past top-k keys is also masked at its size class and its concentrator's settings derived. ``logits`` is the
    library's DeepGEMM logits Definition for the card."""

    logits: FunctionDefinition

    def launches(self, shape: Shape, model: Model, configuration: Configuration) -> tuple[Launch, ...]:
        """At a layer that selects its own keys; ``q`` and ``w`` of the query launch's outputs are the inputs named
        ``q``, ``w`` of its logits calls, wired by `SparseMla`."""
        ix = sparse_mla(model, shape).indexer
        if not ix.own:
            raise Refused("no-kernel", f"layer {shape.layer} reuses an earlier layer's selection")
        rows = split(shape, configuration, ix.topk)
        decode, prefill = range(rows.sparse), range(rows.sparse, len(rows.keys))
        out: list[Launch] = []
        for part, (logits, topk) in ((prefill, ("vllm.utils.deep_gemm.fp8_mqa_logits", "top_k_per_row_prefill")),
                                     (decode, ("vllm.utils.deep_gemm.fp8_paged_mqa_logits", "persistent_topk"))):
            if not part:
                continue
            if part is prefill and sum(rows.keys[t] for t in part) > MAX_LOGITS:
                raise Refused("no-kernel", f"layer {shape.layer}: prefill logits past one launch's budget")
            out.append(Launch(signature=_sig(logits, Entry.PYTHON, ("logits",)), calls=tuple(
                _call(self.logits, {"N": rows.keys[t], "H": ix.heads, "D": ix.dim},
                      {"q": _a("q"), "w": _a("weights"), "k": _a("kv_cache", WHOLE, PAGED), "ks": _a("kv_cache", WHOLE, PAGED)},
                      {"logits": _a("logits")}, range(t, t + 1)) for t in part)))
            at = len(out) - 1
            calls: list[Call] = []
            for i, t in enumerate(part):
                calls += self._select(ix.topk, rows.keys[t], t, Wired(launch=at, call=i, port="logits", columns=None),
                                      Wired(launch=at + 1, call=len(calls) + 1, port="mask", columns=None))
            out.append(Launch(signature=_sig(f"verity_dsa_topk.{topk}.default", Entry.DISPATCHER, ("indices",),
                                             order=Canonical(pin=TOPK_PIN)), calls=tuple(calls)))
        return tuple(out)

    @staticmethod
    def _select(topk: int, keys: int, t: int, logits: Wired, mask: Wired) -> tuple[Call, ...]:
        """Token ``t``'s selection; a row past ``topk`` keys is also masked at its size class (its logits padded) and its
        settings read from the mask, ``mask`` being where that call lands."""
        one = range(t, t + 1)
        if keys <= topk:
            return (_call(dsa.DsaTopKShortRow, {"TOPK": topk}, {"len": _a("lengths")}, {"indices": _a("indices")}, one),)
        size = long_row_keys(keys, topk)
        return (_call(dsa_topk_mask.DsaTopKRow, {"N": keys, "TOPK": topk}, {"scores": logits}, {"indices": _a("indices")}, one),
                _call(dsa_topk_mask.DsaTopKMask, {"N": size, "TOPK": topk}, {"scores": _a("logits")}, {"mask": _a("workspace")},
                      one),
                _call(dsa_topk_mask.DsaButterflySettings, {"N": size, "K": topk}, {"mask": mask}, {"settings": _a("workspace")},
                      one))


@dataclass(frozen=True, kw_only=True)
class RaggedAttention:
    """TRT-LLM-gen's ragged MHA of each prefill row over its own prompt's rows up to it, with ``dot`` the tensor-core
    step; a prefill with context also reads its earlier rows back from the fp8 cache."""

    dot: FunctionDefinition

    def launches(self, shape: Shape, model: Model, configuration: Configuration) -> tuple[Launch, ...]:
        a = sparse_mla(model, shape)
        heads = {"NH": a.heads, "DN": a.nope, "DR": a.rope, "DV": a.v_head, "BN": TILE_KV, "DOT": self.dot, "SCALE": a.scale}
        calls, row = [], 0
        for s in shape.spans:
            for i in range(s.length):
                one, ins = range(row, row + 1), {"q": _a("query"), "k": _a("key"), "v": _a("value")}
                if s.start:
                    calls.append(_call(ragged_mha_trtllm.RaggedMhaContextTrtllm, {"C": s.start, "T": i + 1, **heads},
                                       {**ins, "kc": _a("key_context"), "vc": _a("value_context")}, {"out": _a("out")}, one))
                else:
                    calls.append(_call(ragged_mha_trtllm.RaggedMhaTrtllm, {"T": i + 1, **heads, "LSE": False}, ins,
                                       {"out": _a("out")}, one))
                row += 1
        return (Launch(signature=_sig("flashinfer.prefill.trtllm_ragged_attention_deepseek", Entry.PYTHON, ("out",),
                                      constants={"bmm2_scale": 1, "o_sf_scale": 1, "window_left": -1}), calls=tuple(calls)),)


@dataclass(frozen=True, kw_only=True)
class SparseMla:
    """A layer's sparse latent attention over the fp8 latent cache, from the input norm's output to the output
    projection: the latent projection, the fused norms and rope that write the caches, the query's projection and
    absorption, its quantization, the indexer at a layer that selects its own keys, TRT-LLM-gen's sparse MLA of the
    decode rows, the dense prefills' ragged MHA, the value absorption and the output projection. ``linear`` is the
    block-FP8 linear, ``bf16_linear`` the indexer's weights projection, ``batched`` the latent absorptions (B, K and N
    bound per call), ``dot`` and ``kv_dot`` the bf16 and e4m3 tensor-core steps."""

    linear: Kernel
    bf16_linear: Kernel
    batched: FunctionDefinition
    dot: FunctionDefinition
    kv_dot: FunctionDefinition
    indexer: SparseMlaIndexer
    ragged: RaggedAttention

    def launches(self, shape: Shape, model: Model, configuration: Configuration) -> tuple[Launch, ...]:
        if configuration.kv_cache_dtype != "fp8":
            raise Refused("no-kernel", f"sparse MLA over a {configuration.kv_cache_dtype} latent cache")
        a, h = sparse_mla(model, shape), model.hidden
        ix, latent = a.indexer, a.kv_latent + a.rope
        own = ix.own and shape.draft_pass == 0
        rows = split(shape, configuration, ix.topk)
        n, sparse, dense = len(rows.keys), range(rows.sparse), range(rows.sparse, len(rows.keys))
        every = range(n)
        b = Builder()

        def linear(kernel: Kernel, k: int, n_: int, x: Wired | None, at: Shape = shape) -> dict[str, Wired]:
            return b.add(kernel.launches(replace(at, features=(k, n_)), model, configuration), {"x": x} if x else None)

        qkv = linear(self.linear, h, a.q_latent + latent, None)["out"]
        wk = linear(self.bf16_linear, h, ix.dim + ix.heads, None)["out"] if own else None
        norm = b.add((self._norm_rope(a, model, every, qkv, wk),))
        q = linear(self.linear, a.q_latent, a.heads * (a.nope + a.rope), norm["q"])["out"]
        heads = [range(j * (a.nope + a.rope), (j + 1) * (a.nope + a.rope)) for j in range(a.heads)]
        nope = cut(q, *(range(r.start, r.start + a.nope) for r in heads))
        absorbed = b.add((self._bmm(a.heads, a.nope, a.kv_latent, nope, every),))["out"]
        iq = linear(self.linear, a.q_latent, ix.heads * ix.dim, norm["q"])["out"] if own else None
        mqa = b.add((self._query(a, every, absorbed, cut(q, *(range(r.start + a.nope, r.stop) for r in heads)), iq, wk),))
        settings: dict[int, Wired] = {}
        if own:
            base = len(b.launches)
            launches = self.indexer.launches(shape, model, configuration)
            b.add(launches, {"q": mqa["iq"], "w": mqa["iw"]})
            for k, launch in enumerate(launches):
                for i, c in enumerate(launch.calls):
                    if "settings" in c.outputs and c.rows is not None:
                        settings[c.rows.start] = Wired(launch=base + k, call=i, port="settings", columns=None)
        outs: list[Wired] = []
        query = mqa["q"]
        if sparse and dense:
            b.add((self._bmm(a.heads, a.nope, a.kv_latent, nope, sparse),))
            query = b.add((Launch(signature=_sig("_C.static_scaled_fp8_quant.default", Entry.DISPATCHER, ("result",)), calls=(
                _call(fp8_static.Fp8StaticQuantCudaRow, {"N": a.heads * latent}, {"x": _a("input"), "scale": _a("scale", SHARED, FLAT)},
                      {"q": _a("result")}, sparse),)),))["q"]
        if sparse:
            attended = b.add((self._sparse(a, model, configuration, rows, sparse, query, settings),))["out"]
            outs.append(b.add((self._bmm(a.heads, a.kv_latent, a.v_head, attended, sparse),))["out"])
        if dense:
            dense_shape = replace(shape, spans=rows.prefills)
            b.add((Launch(signature=_sig("_C.rotary_embedding.default", Entry.DISPATCHER, ("query",)), calls=(
                _call(RoPEHeadGptJV2, {"D": a.rope}, {"x": _a("query"), "cs": _a("cos_sin_cache", WHOLE, FLAT)},
                      {"out": _a("query")}, range(n * a.heads)),)),))
            linear(self.linear, a.kv_latent, a.heads * (a.nope + a.v_head), None, dense_shape)
            if any(s.start for s in rows.prefills):
                b.add((Launch(signature=_sig("_C_cache_ops.gather_and_maybe_dequant_cache.default", Entry.DISPATCHER, ("dst",)), calls=(
                    _call(fp8_static.Fp8KvDequantRow, {"N": latent}, {"cache": _a("src_cache", WHOLE, PAGED),
                                                                    "scale": _a("scale", SHARED, FLAT)},
                          {"row": _a("dst")}, range(sum(s.start for s in rows.prefills))),)),))
            outs.append(b.add(self.ragged.launches(dense_shape, model, configuration))["out"])
        o = outs[0] if len(outs) == 1 else None
        linear(self.linear, a.heads * a.v_head, h, o)
        return b.done()

    def _norm_rope(self, a: SparseMLA, model: Model, every: range, qkv: Wired, wk: Wired | None) -> Launch:
        ql, latent = a.q_latent, a.kv_latent + a.rope
        calls = [_call(dsa_norm.DsaRMSNorm, {"N": ql, "EPS": model.eps},
                       {"x": cut(qkv, range(0, ql)), "w": _a("q_weight", SHARED, FLAT)}, {"q": _a("q_c_out_ptr")}, every),
                 _call(dsa_ds_mla.DsaLatentRowFp8, {"KVL": a.kv_latent, "R": a.rope, "EPS": model.eps},
                       {"kv": cut(qkv, range(ql, ql + latent)), "w": _a("kv_weight", SHARED, FLAT),
                        "cs": _a("kpe_rope_cos_sin_cache_ptr", TOKEN, PAGED), "scale": _a("k_scale", SHARED, FLAT)},
                       {"latent": _a("kv_out_ptr"), "cache": _a("mla_cache_ptr", TOKEN, PAGED)}, every)]
        if wk is not None:
            calls.append(_call(dsa.DsaIndexerKRow, {"D": a.indexer.dim, "ROPE": a.rope, "EPS": a.indexer.eps},
                               {"k": cut(wk, range(0, a.indexer.dim)), "w": _a("index_k_norm_weight", SHARED, FLAT),
                                "b": _a("index_k_norm_bias", SHARED, FLAT), "cs": _a("kpe_rope_cos_sin_cache_ptr", TOKEN, PAGED)},
                               {"k": _a("indexer_cache_ptr", TOKEN, PAGED), "ks": _a("indexer_cache_scale_ptr", TOKEN, PAGED)},
                               every))
        return Launch(signature=_sig("vllm.models.deepseek_v32.common.kernels._fused_norm_rope_kernel", Entry.TRITON,
                                     ("q_c_out_ptr", "kv_out_ptr", "mla_cache_ptr", "indexer_cache_ptr", "indexer_cache_scale_ptr"),
                                     constants={"MLA_CACHE_FP8": True, "MLA_CACHE_DS_MLA": False, "INDEX_ROPE_INTERLEAVE": True},
                                     warps=4), calls=tuple(calls))

    def _bmm(self, heads: int, k: int, n: int, x: Wired, rows: range) -> Launch:
        return Launch(signature=_sig("aten.bmm.default", Entry.DISPATCHER, ()), calls=(_call(
            self.batched, {"B": heads, "K": k, "N": n, "DOT": self.dot}, {"x": x, "w": _a("mat2", SHARED, FLAT)},
            {"out": _a("result")}, rows),))

    def _query(self, a: SparseMLA, every: range, absorbed: Wired, pe: Wired, iq: Wired | None, wk: Wired | None) -> Launch:
        calls = [_call(dsa_e4m3.DsaMqaQCuteDsl, {"NH": a.heads, "NOPE": a.kv_latent, "R": a.rope, "SCALE": Q_SCALE},
                       {"x": absorbed, "pe": pe, "cs": _a("rope_cache", TOKEN, PAGED)}, {"q": _a("mqa_output")}, every)]
        if iq is not None and wk is not None:
            ix = a.indexer
            calls.append(_call(dsa_e4m3.DsaIndexerQCuteDsl, {"H": ix.heads, "D": ix.dim, "ROPE": a.rope},
                               {"q": iq, "cs": _a("rope_cache", TOKEN, PAGED), "w": cut(wk, range(ix.dim, ix.dim + ix.heads))},
                               {"iq": _a("idx_q_fp8"), "iw": _a("idx_weights_out")}, every))
        return Launch(signature=_sig("vllm.models.deepseek_v32.nvidia.ops.fused_q_cutedsl.fused_q_cutedsl", Entry.PYTHON, ("mqa_output", "idx_q_fp8", "idx_weights_out")),
                      calls=tuple(calls))

    def _sparse(self, a: SparseMLA, model: Model, configuration: Configuration, rows: Rows_, sparse: range, q: Wired,
                settings: dict[int, Wired]) -> Launch:
        topk, latent = a.indexer.topk, a.kv_latent + a.rope
        ns = ctas_kv(len(sparse), sms=configuration.card.sms, heads=a.heads, max_seq_len=topk, top_k=topk, dim_v=a.kv_latent)
        heads = [range(j * latent, (j + 1) * latent) for j in range(a.heads)]
        q_nope = cut(q, *(range(r.start, r.start + a.kv_latent) for r in heads))
        q_rope = cut(q, *(range(r.start + a.kv_latent, r.stop) for r in heads))
        calls: list[Call] = []
        for t in sparse:
            keys, one = rows.keys[t], range(t, t + 1)
            kv: Arg | Wired = _a("kv_cache", WHOLE, PAGED)
            if keys > topk:
                size = long_row_keys(keys, topk)
                sw = settings.get(t, _a("block_tables"))
                gather = (_call(dsa_topk_mask.DsaButterflyRowsPad, {"T": keys, "N": size, "K": topk, "W": latent, "E": CACHE_BITS},
                                {"sw": sw, "rows": kv, "pad": _a("kv_cache", SHARED, PAGED)}, {"rows": _a("kv_cache", WHOLE, PAGED)},
                                one) if keys < size else
                          _call(dsa_topk_mask.DsaButterflyRows, {"N": size, "K": topk, "W": latent, "E": CACHE_BITS},
                                {"sw": sw, "rows": kv}, {"rows": _a("kv_cache", WHOLE, PAGED)}, one))
                calls.append(gather)
                kv = Wired(launch=0, call=len(calls) - 1, port="rows", columns=None)
            calls.append(_call(SparseMlaE4m3Trtllm, {"T": min(keys, topk), "NS": ns, "NH": a.heads, "DR": a.rope,
                                                     "DV": a.kv_latent, "BN": TILE_KV, "DOT": self.kv_dot,
                                                     "SCALE": a.scale, "OSCALE": K_SCALE},
                               {"q_nope": q_nope, "q_rope": q_rope, "kv": kv}, {"out": _a("out")}, one))
        return Launch(signature=_sig("flashinfer.decode.trtllm_batch_decode_with_kv_cache_mla", Entry.PYTHON, ("out",), scratch=("workspace_buffer",)),
                      calls=tuple(calls))
