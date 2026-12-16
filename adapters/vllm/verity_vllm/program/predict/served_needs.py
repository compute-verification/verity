"""What the served DeepSeek-sparse-attention engine calls for one decode step under MTP drafting, counted from the advice alone:
each Definition by id with its calls, as the fold binds the engine's logged calls (`observe.fold.patterns`), and where a step is
past what this counts, the refusal in its place (`Need.gap`).

The engine is stock vLLM's recipe on a tensor-parallel rank: the fp8 latent cache read by the TRT-LLM-gen sparse MLA, DeepGEMM's
block-FP8 linears, FlashInfer's TRT-LLM MoE and fused all-reduce norm, cuBLAS's bf16 GEMMs at the device pin's routes, CUDA
graphs, and MTP drafting of ``k`` tokens (vLLM's padded proposer, `observe.fold.patterns.draft`).  A step runs three kinds of
forward pass:

- the target model over the step's rows, its row-wise kernels at the step's CUDA-graph launch;
- the draft layer's first pass over the same rows at the same launch, with its own indexer;
- k - 1 further draft passes over one row a request, launched at the capture size covering the requests, each reusing the
  selection its first pass made for the row it continues from (the request's last kept row), so it computes no indexer.

A row-wise kernel counts its launch's rows, padding included, but attention, its indexer, the norms fused into them, the fused
all-reduce norm and the draft layer's embedding count the pass's own rows; a route that depends on a launch reads the launch.
The target's embedding counts its launch and its all-reduce the step's rows, as the fold states them.  The logits rows are a
drafting request's rows and one row of any other; each draft pass selects one token a request.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from verity.circuits.defs import bind
from verity_vllm.program.frontend.target_profile import TargetProfile

from .common import Unexpressible, kind
from .step_needs import Need, _id

__all__ = ["Request", "ServedNeeds", "capture_sizes", "step_requests"]

#: the TRT-LLM-gen sparse MLA's keys a row (vLLM's sparse_mla_top_k): the indexer's top-k
TOPK = 2048
#: the bits of a word of the fp8 latent cache
CACHE_BITS = 8
#: the decode query's quantization scale vLLM's cuteDSL kernel takes over the fp8 cache (`dsa_cache.SERVED_Q_SCALE`)
Q_SCALE = 1.0
#: the eps of the indexer's key LayerNorm, which vLLM fixes rather than reads from config.json
INDEXER_K_EPS = 1e-6
#: num_warps of vLLM's fused embedding and eh-norm Triton launch for the draft layer
EH_NORM_WARPS = 4


@dataclass(frozen=True)
class Request:
    """One request's rows of the step: ``start`` its first row's true position (the advice's start less the drafts its previous
    step rejected), ``rows`` its query rows, ``drafts`` the draft tokens it verifies (k for a decoding request, 0 for a prompt's
    rows), ``kept`` the rows the sample kept (its accepted drafts and the bonus token), whose last the later draft passes continue
    from, None where the advice does not state it (a request's last step, whose emitted tokens stop at its finish while the
    draft passes run on), and ``greedy`` whether it samples greedily."""
    start: int
    rows: int
    drafts: int
    kept: int | None
    greedy: bool = True


def capture_sizes(k: int, max_num_seqs: int, max_num_batched_tokens: int, largest: int = 1024) -> tuple[int, ...]:
    """The token counts vLLM d9105ea80 captures its CUDA graphs at for an engine drafting ``k`` tokens (its
    ``_set_cudagraph_sizes`` and ``adjust_cudagraph_sizes_for_spec_decode``): its default sizes up to ``largest`` and each
    uniform decode's, every one rounded up to a multiple of a decoding request's k + 1 rows."""
    q = k + 1
    top = min(max_num_seqs * q * 2, largest)
    most = min(max_num_seqs, largest)
    counts = {n for n in (1, 2, 4) if n <= most} | set(range(8, min(most + 1, 256), 8)) | set(range(256, most + 1, 16)) | {most}
    uniform = {n * q for n in counts if n * q <= top}
    top = min(max_num_batched_tokens, top)
    sizes = {s for s in (1, 2, 4, *range(8, 256, 8), *range(256, top + 1, 16), *uniform) if s <= top}
    return tuple(sorted({-(-s // q) * q for s in sizes if -(-s // q) * q <= top}))


def step_requests(record: Mapping[str, Any], previous: Mapping[str, Any] | None, prompts: Mapping[str, int],
                  greedy: Mapping[str, bool]) -> list[Request]:
    """An advice step ``record``'s requests, read with the step before it (``previous``, None of the first) and each
    request's prompt length and whether it samples greedily (its ``arrive`` record's).  A request's rows are a prompt's where
    the step admits or resumes it or they start inside its prompt, and else one verified token and its drafts.  The scheduler
    states a decoding request's start before it knows what the step before rejected of its drafts (async scheduling), so its
    first row's true position is the stated start less those rows.  The rows a step's sample kept are the tokens it emitted, or the
    record's ``kept`` where they differ; a record that states neither for a request that finishes short of its rows
    (a trace older than ``kept``) leaves them unstated."""
    def kept_of(rec: Mapping[str, Any], rid: str) -> int | None:
        n = (rec.get("kept") or {}).get(rid, rec["emitted"].get(rid))
        return None if n is None else int(n)

    def prompt_rows(rec: Mapping[str, Any], rid: str, start: int) -> bool:
        return rid in (rec.get("new") or ()) or rid in (rec.get("resumed") or ()) or start < int(prompts.get(rid, 0))

    before = {rid: (int(start or 0), int(n)) for rid, start, n in previous["rows"]} if previous else {}
    out = []
    for rid, start, n in record["rows"]:
        start, n = int(start or 0), int(n)
        prompt = prompt_rows(record, rid, start)
        if previous and rid in before and not prompt and not prompt_rows(previous, rid, before[rid][0]):
            last = kept_of(previous, rid)
            if last is not None:
                start -= before[rid][1] - last
        drafts = 0 if prompt else n - 1
        kept = kept_of(record, rid)
        short = rid not in (record.get("kept") or {}) and rid in (record.get("finished") or {})
        if kept is not None and (not 1 <= kept <= drafts + 1 or short and kept < drafts + 1):
            kept = None
        out.append(Request(start, n, drafts, kept, bool(greedy.get(rid, True))))
    return out


class ServedNeeds:
    """The served engine's needs at one rank (``rank`` of ``world``) for checkpoint ``hf_config`` on ``target``, its CUDA graphs
    captured at ``capture_sizes`` and drafting ``k`` tokens.  ``collectives_device`` is the device whose captured all-reduce
    routes bind the fused all-reduce norm (`tp_allreduce.device_of`); None reads `tp_allreduce.CAPTURE_DEVICE`, as the fold does
    for a record whose header names no GPU.  The embedding's all-reduce is the plain `AllReduce_v2`, as the fold binds it for a
    record that states no all-reduce settings (`patterns.collectives.allreduce_settings`)."""

    def __init__(self, hf_config: Mapping[str, Any], *, world: int, rank: int, target: TargetProfile, capture_sizes: Sequence[int],
                 k: int, collectives_device: tuple[str, int] | None = None) -> None:
        from verity_vllm.program.frontend import targets as TG
        c = hf_config
        self.world, self.rank, self.k, self.tp = int(world), int(rank), int(k), target
        self.capture_sizes = tuple(sorted(int(s) for s in capture_sizes))
        self.collectives_device = collectives_device
        self.H, self.V, self.EPS = int(c["hidden_size"]), int(c["vocab_size"]), float(c["rms_norm_eps"])
        self.NL, self.dense = int(c["num_hidden_layers"]), int(c["first_k_dense_replace"])
        self.indexer_layers = frozenset(L for L, t in enumerate(c["indexer_types"][:self.NL]) if t == "full")
        self.NH = int(c["num_attention_heads"]) // self.world
        self.QL, self.KVL, self.R = int(c["q_lora_rank"]), int(c["kv_lora_rank"]), int(c["qk_rope_head_dim"])
        self.NOPE, self.VH = int(c["qk_nope_head_dim"]), int(c["v_head_dim"])
        self.IH, self.ID = int(c["index_n_heads"]), int(c["index_head_dim"])
        self.E, self.TOPK_E = int(c["n_routed_experts"]), int(c["num_experts_per_tok"])
        self.RSF = float(c["routed_scaling_factor"])
        self.I, self.SI = int(c["intermediate_size"]) // self.world, int(c["moe_intermediate_size"]) // self.world
        if int(c["index_topk"]) != TOPK:
            raise Unexpressible(f"vocabulary cannot express: an indexer top-k of {c['index_topk']} (the served sparse MLA's is {TOPK})")
        if int(c.get("num_nextn_predict_layers") or 0) != 1:
            raise Unexpressible(f"vocabulary cannot express: {c.get('num_nextn_predict_layers')} MTP layers (the draft layer is one)")
        self.VS = self.V // self.world
        self.dot = TG.tensor_core_dot(target)
        self._memo: dict[tuple, Need] = {}

    def _bind(self, fn: Any, **statics: object) -> Need:
        key = (fn, tuple(sorted(statics.items(), key=lambda kv: kv[0])))
        if key not in self._memo:
            f = bind(fn, **statics)
            self._memo[key] = Need(f.name, f.id)
        return self._memo[key]

    def _kind(self, role: str, **statics: object) -> Need:
        key = (role, tuple(sorted(statics.items(), key=lambda kv: kv[0])))
        if key not in self._memo:
            f = kind(role, **statics)
            self._memo[key] = Need(f.name, f.id)
        return self._memo[key]

    def launch(self, tokens: int) -> int:
        """The tokens a pass of ``tokens`` rows launches its captured kernels at (`targets.graph_tokens`)."""
        from verity_vllm.program.frontend.targets import graph_tokens
        return graph_tokens(int(tokens), self.capture_sizes)

    def step(self, requests: Sequence[Request], launch: int) -> Counter[Need]:
        """One decode step at this rank -> each Need with its calls; ``launch`` is the step's CUDA-graph launch.  A request past
        the drafting width (k + 1 rows: a prompt's chunk, a resume) is refused, one gap a request, and the step counts nothing else,
        for every launch-wide count reads its rows."""
        wide = [r for r in requests if r.rows > self.k + 1]
        if wide:
            return Counter({Need("served-prefill", _id("rows", ROWS=r.rows, KEYS=r.start + r.rows),
                                 f"query rows past the drafting width ({self.k + 1}) under drafting", "no"): 1 for r in wide})
        need: Counter[Need] = Counter()

        def add(pairs: list[tuple[Need, int]]) -> None:
            for nd, n in pairs:
                if n:
                    need[nd] += n

        M, R, q = int(launch), sum(r.rows for r in requests), len(requests)
        M2 = self.launch(q)
        keys: list[int | range] = [r.start + i + 1 for r in requests for i in range(r.rows)]
        if any(r.kept is not None and not 1 <= r.kept <= r.drafts + 1 for r in requests):
            raise ValueError(f"kept rows {[r.kept for r in requests]} outside 1 to drafts + 1 ({[r.drafts for r in requests]})")
        later = [r.start + r.kept if r.kept is not None else range(r.start + 1, r.start + r.drafts + 2) for r in requests]

        add([(self.shard(), M), (self._all_reduce(), R), (self._rmsnorm(M), M)])
        layers = Counter((L >= self.dense, L in self.indexer_layers) for L in range(self.NL))
        for (moe, indexer), times in layers.items():
            add([(nd, n * times) for nd, n in self._layer(M, R, keys, moe=moe, indexer=indexer)])
        add(self._draft_pass(M, R, keys, indexer=True))
        for _ in range(self.k - 1):
            add(self._draft_pass(M2, q, later, indexer=False))
        add(self._head(requests))
        return need

    def shard(self) -> Need:
        from verity_vllm.definitions.registry import b1_tp2
        return self._bind(b1_tp2.EmbeddingShard, VS=self.VS, H=self.H, START=self.rank * self.VS)

    def _all_reduce(self) -> Need:
        from verity_vllm.definitions.registry import b1_tp2
        f = b1_tp2.all_reduce(self.world, self.H)
        return Need(f.name, f.id)

    def _rmsnorm(self, M: int) -> Need:
        from verity_vllm.definitions.registry import cuda_rmsnorm as C
        return self._bind(C.RMSNormCudaVector8, N=self.H, EPS=self.EPS, BLOCK=C.launch_block(M, self.H, fused=False))

    def _draft_pass(self, M: int, n: int, keys: list[int | range], *, indexer: bool) -> list[tuple[Need, int]]:
        """One pass of the draft layer over ``n`` rows launched at ``M``: its embedding and eh-norm of the pass's rows, eh_proj and
        the input norm at its launch, and its decoder layer."""
        from verity_vllm.definitions.registry import mtp_draft
        block = 1 << (self.H - 1).bit_length()
        return [(self.shard(), n), (self._all_reduce(), n),
                (self._bind(mtp_draft.MtpEhNorm, H=self.H, BLOCK=block, WARPS=EH_NORM_WARPS, EPS=self.EPS), n),
                (self._cublas(M, 2 * self.H, self.H), M), (self._rmsnorm(M), M),
                *self._layer(M, n, keys, moe=True, indexer=indexer)]

    def _layer(self, M: int, n: int, keys: list[int | range], *, moe: bool, indexer: bool) -> list[tuple[Need, int]]:
        """A decoder layer over ``n`` rows (their key counts ``keys``, a range of the counts a row may have where the advice does
        not state it) launched at ``M``; ``indexer`` is whether it selects its rows' keys itself (a later draft pass reuses its first
        pass's selection)."""
        out = self._attention(M, n, keys, indexer)
        out.append((self._fused_norm(M), 2 * n))
        return out + (self._moe(M) if moe else self._mlp(M))

    def _fp8_linear(self, M: int, K: int, N: int) -> list[tuple[Need, int]]:
        from verity_vllm.definitions.registry import deepgemm as DG
        return [(self._bind(DG.Fp8GroupQuantUe8m0Byte, K=K), M), (self._bind(DG.ScaledMmMxf8Rows, K=K, N=N), M)]

    def _attention(self, M: int, n: int, keys: list[int | range], indexer: bool) -> list[tuple[Need, int]]:
        from verity_vllm.definitions.registry import dsa, dsa_ds_mla, dsa_e4m3, dsa_topk_mask
        from verity_vllm.definitions.registry.dsa_norm import DsaRMSNorm
        from verity_vllm.definitions.registry.sparse_mla_trtllm import (
            SPARSE_MLA_E4M3_TRTLLM_GLM53,
            SparseMlaE4m3Trtllm,
            ctas_kv,
        )
        from verity_vllm.program.frontend.rules.vllm_dsa import long_row_keys
        NH, KVL, R = self.NH, self.KVL, self.R
        out = [*self._fp8_linear(M, self.H, self.QL + KVL + R), *self._fp8_linear(M, self.QL, NH * (self.NOPE + R)),
               *self._fp8_linear(M, NH * self.VH, self.H),
               (self._kind("batched_gemm", B=NH, K=self.NOPE, N=KVL, DOT=self.dot), M),
               (self._bind(DsaRMSNorm, N=self.QL, EPS=self.EPS), n), (self._bind(dsa_ds_mla.DsaLatentRowFp8, KVL=KVL, R=R, EPS=self.EPS), n),
               (self._bind(dsa_e4m3.DsaMqaQCuteDsl, NH=NH, NOPE=KVL, R=R, SCALE=Q_SCALE), n),
               (self._kind("batched_gemm", B=NH, K=KVL, N=self.VH, DOT=self.dot), n)]
        if indexer:
            out += [*self._fp8_linear(M, self.QL, self.IH * self.ID), (self._cublas(M, self.H, self.ID + self.IH), M),
                    (self._bind(dsa.DsaIndexerKRow, D=self.ID, ROPE=R, EPS=INDEXER_K_EPS), n),
                    (self._bind(dsa_e4m3.DsaIndexerQCuteDsl, H=self.IH, D=self.ID, ROPE=R), n)]
        NS = ctas_kv(n, sms=int(self.tp.num_sms), max_seq_len=TOPK, top_k=TOPK)
        W = KVL + R
        for T in keys:
            if isinstance(T, range):
                out += self._unstated_keys(T, NS, indexer)
                continue
            N = long_row_keys(T, TOPK) if T > TOPK else 0
            if indexer:
                out.append((self._bind(dsa.DsaMqaLogitsBlackwell, N=T, H=self.IH, D=self.ID), 1))
                out += ([(self._bind(dsa_topk_mask.DsaTopKRow, N=T, TOPK=TOPK), 1), (self._bind(dsa_topk_mask.DsaTopKMask, N=N, TOPK=TOPK), 1),
                         (self._bind(dsa_topk_mask.DsaButterflySettings, N=N, K=TOPK), 1)] if N else
                        [(self._bind(dsa.DsaTopKShortRow, TOPK=TOPK), 1)])
            if N:
                out.append((self._bind(dsa_topk_mask.DsaButterflyRowsPad, T=T, N=N, K=TOPK, W=W, E=CACHE_BITS) if T < N else
                            self._bind(dsa_topk_mask.DsaButterflyRows, N=N, K=TOPK, W=W, E=CACHE_BITS), 1))
            out.append((self._bind(SparseMlaE4m3Trtllm, T=min(T, TOPK), NS=NS, **SPARSE_MLA_E4M3_TRTLLM_GLM53), 1))
        return out

    def _unstated_keys(self, keys: range, NS: int, indexer: bool) -> list[tuple[Need, int]]:
        """A row whose key count the advice does not state, one of ``keys``: its sparse MLA where that reads none of them (each
        count past TOPK), and a refusal in place of each call whose statics do."""
        from verity_vllm.definitions.registry.sparse_mla_trtllm import (
            SPARSE_MLA_E4M3_TRTLLM_GLM53,
            SparseMlaE4m3Trtllm,
        )
        if indexer:
            raise ValueError("a row that selects its own keys has a key count the advice states")
        why = "the rows a finishing request's sample kept (its emitted tokens stop at the finish)"
        what = _id("row", KEYS=f"{keys.start}..{keys.stop - 1}")
        out = [(Need("dsa-sparse-mla-rows", what, why, "at other statics"), 1)] if keys.stop - 1 > TOPK else []
        return out + [(self._bind(SparseMlaE4m3Trtllm, T=TOPK, NS=NS, **SPARSE_MLA_E4M3_TRTLLM_GLM53) if keys.start > TOPK else
                       Need("sparse-mla", what, why, "at other statics"), 1)]

    def _cublas(self, M: int, K: int, N: int, phase: str = "linear") -> Need:
        """cuBLAS's bf16 GEMM of M rows at the route the device pin names (`patterns.cublas`); refused where it names none."""
        from verity_vllm.definitions.registry.bf16_gemm_check import default_cublas_route
        try:
            route = default_cublas_route(phase, M, K, N, self.tp.device_name)
        except KeyError as e:
            route, why = None, f"no route pin: {e.args[0]}"
        else:
            why = "no captured route"
        if route is None:
            return Need("cublas-bf16-gemm", _id(f"cublas-{phase}", K=K, N=N, M=M), why, "at other statics")
        if phase == "linear":
            return (self._kind("cublas_splitk_gemm", K=K, N=N, DOT=self.dot, **route[1]) if route[0] == "splitk" else
                    self._kind("gemm_dot", K=K, N=N, DOT=self.dot))
        return self._kind("cublas_splitk_gemm_f32out" if route[0] == "splitk" else "cublas_gemm_f32out", K=K, N=N, DOT=self.dot, **route[1])

    def _router(self, M: int) -> Need:
        """The MoE gate at a launch of M: the tier vLLM's `GateLinear` dispatches (`targets.router_gemm_tier`)."""
        from verity_vllm.definitions.registry.bf16_gemm_check import DEFAULT_LL_BF16_FMA
        from verity_vllm.program.frontend import targets as TG
        from verity_vllm.program.frontend.rules.vllm_bindings.bf16_gemm import _f32out_phase
        K, N = self.H, self.E
        tier, st = TG.router_gemm_tier(self.tp, M, K, N)
        if tier == "cublas":
            return self._cublas(M, K, N, _f32out_phase(K, N))
        if tier == "dotprod":
            return self._kind("ll_bf16_dotprod", N=N, K=K, FMA=DEFAULT_LL_BF16_FMA, **st)
        return self._kind("ll_bf16_splitk", N=N, K=K, DOT=self.dot, **st)

    def _fused_norm(self, M: int) -> Need:
        """The fused all-reduce norm at a launch of M: the binding of the captured fused entries covering M at the collectives'
        device (`patterns.collectives.TpFusedAllReduceRmsNorm`), refused unless they name one."""
        from verity_vllm.definitions.registry import tp_allreduce as AR
        from verity_vllm.definitions.registry import tp_allreduce_trtllm as TT
        device = self.collectives_device or AR.CAPTURE_DEVICE
        bound = {(d, tuple(sorted(st.items()))) for d, st in (TT.fused_binding(c, self.world, M, self.H, self.EPS, device[1])
                                                               for c in AR.CAPTURED if c.route == "fused" and c.N == self.H
                                                               and c.lo <= M <= c.hi and c.device in (None, device))}
        if len(bound) != 1:
            return Need("fused-allreduce-rmsnorm", _id("allreduce-rmsnorm-fused", N=self.H, M=M),
                        f"no one captured fused binding at {device} ({len(bound)})", "at other statics")
        defn, statics = bound.pop()
        return self._bind(defn, **dict(statics))

    def _moe(self, M: int) -> list[tuple[Need, int]]:
        from verity_vllm.definitions.registry import b1, trtllm_moe_routed
        from verity_vllm.definitions.registry import deepgemm as DG
        return [(self._router(M), M),
                (self._bind(trtllm_moe_routed.MoeFfnTrtllm, E=self.E, TOPK=self.TOPK_E, SCALE=self.RSF, H=self.H, I=self.SI), M),
                (self._bind(DG.Fp8GroupQuantUe8m0, K=self.H, G=128), M), *self._fp8_linear(M, self.H, 2 * self.SI),
                (self._kind("silu_mul", I=self.SI), M), *self._fp8_linear(M, self.SI, self.H), (self._bind(b1.ResidualAdd, N=self.H), M)]

    def _mlp(self, M: int) -> list[tuple[Need, int]]:
        return [*self._fp8_linear(M, self.H, 2 * self.I), (self._kind("silu_mul", I=self.I), M), *self._fp8_linear(M, self.I, self.H)]

    def _head(self, requests: Sequence[Request]) -> list[tuple[Need, int]]:
        """The LM head, gather and token select of the target's logits rows and of each draft pass's one row a request, and the
        verification of each drafting request's drafts; a request that does not sample greedily is refused its select."""
        from verity_vllm.definitions.registry import b1, b1_tp2, spec
        q, k = len(requests), self.k
        logits = sum(r.drafts + 1 for r in requests)
        gather = b1_tp2.all_gather(self.world, self.VS)
        select = self._bind(b1.TokenSelect, V=self.V)
        out = [(self._cublas(logits, self.H, self.VS), logits), (self._cublas(q, self.H, self.VS), k * q),
               (Need(gather.name, gather.id), logits + k * q), (select, k * q)]
        for r in requests:
            if not r.greedy:
                out.append((Need("token-select", _id("select-sampled", V=self.V, DRAFTS=r.drafts), "sampling under drafting", "no"),
                            r.drafts + 1))
                continue
            out.append((select, r.drafts + 1))
            if r.drafts:
                out.append((self._bind(spec.Accept, K=r.drafts), 1))
        return out
