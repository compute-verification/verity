"""What the engine calls for one step at one rank, counted from the advice alone by walking the model description's blocks:
each Definition by id with its calls, as the fold binds the engine's logged calls (`observe.fold.patterns`), and where a step
is past what this counts, the refusal in its place (`Need.gap`).

A step runs the target model over the step's rows, its row-wise kernels at the step's launch, and, where the engine drafts
``k`` tokens with the model's MTP layer (vLLM's padded proposer, `observe.fold.patterns.draft`), the draft layer's first pass
over the same rows at the same launch and k - 1 further draft passes over one row a request, launched at the capture size
covering the requests.  Each block's kernels are the ones the target's dispatch rows name at the engine's mode, and an
operation with no row naming a Definition there is a refusal naming the row: under batch invariance the eager launch at one
rank (grouped-query attention's), at vLLM's served defaults stock vLLM's recipe for sparse latent attention at one rank or a
tensor-parallel rank (on B300: the fp8 latent cache read by the TRT-LLM-gen sparse MLA, TRT-LLM-gen's ragged MHA for prompts'
chunks whose rows all have at most TOPK keys, DeepGEMM's block-FP8 linears, FlashInfer's TRT-LLM MoE) and, past one rank,
FlashInfer's fused all-reduce norm at the launches it takes, cuBLAS's bf16 GEMMs at the device pin's routes, and CUDA graphs.
Over a quantized cache vLLM has no masked MHA (its ``_is_masked_mha_available``), so a prompt's chunk with a row past TOPK keys
runs the sparse MLA.  A later draft pass reuses the selection its first pass made for the row
it continues from (the request's last kept row, a prompt chunk's last row), so it computes no indexer.

A row-wise kernel counts its launch's rows, padding included, but attention, its indexer, the norms fused into them, the fused
all-reduce norm and the draft layer's embedding count the pass's own rows; a route that depends on a launch reads the launch.
The target's embedding counts its launch and its all-reduce the step's rows, as the fold states them; at one rank the embedding
reads the whole table, fused with layer 0's input norm where the model fuses it, each layer's residual norms are the fused add
and norm of its launch, and no collective runs.  The logits rows are a drafting request's rows and one row of any other; each
draft pass selects one token a request.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from verity.circuits.defs import bind

from verity_vllm.models.model_description import MLP, Attention, Layer, ModelDescription, MoE, SparseMLA, describe
from verity_vllm.dispatch import dispatch, targets
from verity_vllm.dispatch.dsa import TOPK
from verity_vllm.dispatch.target_profile import TargetProfile

__all__ = ["Need", "Request", "ServedNeeds", "Unexpressible", "capture_sizes", "step_requests"]

#: vLLM's k_scale of an MLA layer, which no checkpoint sets: the FP8 cache's bmm2 scale
MLA_K_SCALE = 1.0
#: the bits of a word of the fp8 latent cache
CACHE_BITS = 8
#: the decode query's quantization scale vLLM's cuteDSL kernel takes over the fp8 cache (`dsa_cache.SERVED_Q_SCALE`)
Q_SCALE = 1.0
#: the eps of the indexer's key LayerNorm, which vLLM fixes rather than reads from config.json
INDEXER_K_EPS = 1e-6
#: num_warps of vLLM's fused embedding and eh-norm Triton launch for the draft layer
EH_NORM_WARPS = 4
#: num_warps of vLLM's fused embedding and input-norm Triton launch at one rank, by its block (the hidden size's power of two)
EMBED_NORM_WARPS = {8192: 16}



class Unexpressible(Exception):
    """φ asks for a structure the vocabulary cannot express.  The message names the fact precisely."""


@dataclass(frozen=True)
class Need:
    """One (route, statics) pair a step needs: a Definition's id, or what refused it (`gap`, with `id` naming the statics the refusal
    read as NAME{K=V,...}); `exists` says whether a Definition exists at other statics."""
    route: str
    id: str
    gap: str | None = None
    exists: str = "yes"


def _id(name: str, **statics: object) -> str:
    return f"{name}{{{','.join(f'{k}={v}' for k, v in statics.items())}}}"


def kind(role: str, **statics: Any) -> Any:
    """The Definition the `b1-eager-v3` vocabulary binds for ``role`` at ``statics``, or `Unexpressible` naming why not."""
    from op_circuits.registry import act, b1, cublas_bf16, ll_bf16
    kinds = {
        "silu_mul": lambda I: bind(act.SiluMul, I=I),
        "gemm_dot": lambda K, N, DOT: bind(b1.GemmV2, K=K, N=N, DOT=DOT),
        "cublas_splitk_gemm": lambda K, N, SPLIT_K, DOT: bind(cublas_bf16.CublasSplitKGemmWord, K=K, N=N, SPLIT_K=SPLIT_K, DOT=DOT),
        "cublas_gemm_f32out": lambda K, N, DOT: bind(cublas_bf16.GemmF32OutWord, K=K, N=N, DOT=DOT),
        "cublas_splitk_gemm_f32out": lambda K, N, SPLIT_K, DOT:
            bind(cublas_bf16.CublasSplitKGemmF32OutWord, K=K, N=N, SPLIT_K=SPLIT_K, DOT=DOT),
        "batched_gemm": lambda B, K, N, DOT: bind(cublas_bf16.BatchedGemmWord, B=B, K=K, N=N, DOT=DOT),
        "ll_bf16_dotprod": lambda N, K, BS, VEC, FMA: bind(ll_bf16.LlBf16DotprodGemmWord, N=N, K=K, BS=BS, VEC=VEC, FMA=FMA),
        "ll_bf16_splitk": lambda N, K, SPLIT_K, TILE_K, WARPS, DOT:
            bind(ll_bf16.LlBf16SplitKGemmWord, N=N, K=K, SPLIT_K=SPLIT_K, TILE_K=TILE_K, WARPS=WARPS, DOT=DOT),
    }
    try:
        return kinds[role](**statics)
    except TypeError:
        raise Unexpressible(f"vocabulary 'b1-eager-v3' has no kind for role {role!r} with {statics}") from None


def long_row_keys(n: int, topk: int) -> int:
    """The class a row of n > topk keys is selected over: n rounded up to a multiple of topk."""
    return -(-int(n) // int(topk)) * int(topk)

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


@dataclass(frozen=True)
class _Pass:
    """One forward pass of a step: its launch ``M`` and ``n`` rows, the key counts of the rows its sparse MLA reads (``sparse``),
    each dense prefill's (context, rows), and each request's (start, rows)."""
    M: int
    n: int
    sparse: tuple[int | range, ...]
    dense: tuple[tuple[int, int], ...]
    requests: tuple[tuple[int, int], ...] = ()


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
        n = rec.get("kept", {}).get(rid, rec["emitted"].get(rid))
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
        short = rid not in record.get("kept", {}) and rid in record["finished"]
        if kept is not None and (not 1 <= kept <= drafts + 1 or short and kept < drafts + 1):
            kept = None
        out.append(Request(start, n, drafts, kept, bool(greedy.get(rid, True))))
    return out


class ServedNeeds:
    """The needs of the model's blocks at one rank (``rank`` of ``world``) of checkpoint ``hf_config`` (or its description) on
    ``target``: each layer's attention and feed-forward block in order, its kernels the target's dispatch rows name at the
    engine's mode, the launches padded to ``capture_sizes`` (none: eager) and, drafting ``k`` tokens, the draft layer's passes.
    A block it does not count is refused at construction (`Unexpressible`).  The fused all-reduce norm binds the captured
    all-reduce routes of the target's device, as the fold does for a record whose header declares the target and carries no
    device document (`patterns.collectives.capture_device`).  Past one rank the embedding's all-reduce is the plain
    `AllReduce_v2`, as the fold binds it for a record that states no all-reduce settings (`patterns.collectives.allreduce_settings`)."""

    def __init__(self, hf_config: Mapping[str, Any] | ModelDescription, *, world: int, rank: int, target: TargetProfile,
                 capture_sizes: Sequence[int] = (), k: int = 0) -> None:
        d = hf_config if isinstance(hf_config, ModelDescription) else describe(hf_config)
        self.d, self.world, self.rank, self.k, self.tp = d, int(world), int(rank), int(k), target
        self.capture_sizes = tuple(sorted(int(s) for s in capture_sizes))
        self.H, self.V, self.EPS, self.NL = d.H, d.V, d.EPS, d.NL
        self.VS = self.V // self.world
        self.mla: SparseMLA | None = None
        self.moe: MoE | None = None
        self.mlp: MLP | None = None
        for layer in (*d.layers, *(d.draft if self.k else ())):
            self._take(layer)
        self._refuse_model()
        self.dot = targets.tensor_core_dot(target)
        self._memo: dict[tuple, Need] = {}
        self._rows: dict[object, dict] = {}

    def _take(self, layer: Layer) -> None:
        """Hold ``layer``'s blocks at this rank, refusing one this does not count."""
        a, ffn, tp = layer.attention, layer.ffn, self.tp
        if layer.norms != 2 or layer.parallel:
            raise Unexpressible(f"vocabulary cannot express: {self.d.model_type} with "
                                + ("a parallel residual" if layer.parallel else f"{layer.norms} norms a layer"))
        if isinstance(a, SparseMLA):
            if a.indexer.topk != TOPK:
                raise Unexpressible(f"vocabulary cannot express: an indexer top-k of {a.indexer.topk} (the served sparse MLA's is {TOPK})")
            if not self.k:
                raise Unexpressible("vocabulary cannot express: sparse latent attention but under the served engine drafting with its "
                                    "MTP layer")
            if len(self.d.draft) != 1:
                raise Unexpressible(f"vocabulary cannot express: {len(self.d.draft)} MTP layers (the draft layer is one)")
            self.mla = self._one(self.mla, replace(a, NH=a.NH // self.world, indexer=replace(a.indexer, own=True)))
        else:
            other = [f for f, on in (
                ("attention biases", a.bias), ("a per-head q/k norm", a.qk_norm), ("a sliding window", a.window is not None),
                ("attention logit softcapping", a.softcap is not None), ("a query scalar", a.scale is not None),
                ("a q/k/v clip", a.clip is not None), ("a partial rotary width", a.rotary != a.D)) if on]
            if other:
                raise Unexpressible(f"vocabulary cannot express: {self.d.model_type} with " + ", ".join(other))
            if self.world != 1:
                raise Unexpressible(f"vocabulary cannot express: grouped-query attention at {self.world} ranks (one rank)")
            if not tp.batch_invariant:
                raise Unexpressible("vocabulary cannot express: grouped-query attention under vLLM's default kernels (batch-invariant only)")
        if isinstance(ffn, MoE):
            if tp.batch_invariant:
                raise Unexpressible("vocabulary cannot express: routed experts under batch invariance")
            self.moe = self._one(self.moe, replace(ffn, width=ffn.width // self.world))
        else:
            if ffn.act != "silu" or ffn.bias:
                raise Unexpressible(f"vocabulary cannot express: an MLP of activation {ffn.act!r}" + (" with biases" if ffn.bias else ""))
            self.mlp = self._one(self.mlp, replace(ffn, width=ffn.width // self.world))

    def _one(self, held: Any, block: Any) -> Any:
        if held is not None and held != block:
            raise Unexpressible(f"vocabulary cannot express: {self.d.model_type} with layers of {held} and of {block}")
        return block

    def _refuse_model(self) -> None:
        d = self.d
        other = [f for f, on in ((f"norm {d.norm!r}", d.norm != "rms"), ("a scaled embedding", d.embed_scale),
                                 ("final logit softcapping", d.logit_softcap is not None),
                                 (f"{d.weights} weights", d.weights == "int8" or d.weights != "bf16" and self.tp.batch_invariant)) if on]
        if other:
            raise Unexpressible(f"vocabulary cannot express: {d.model_type} with " + ", ".join(other))

    @property
    def indexer_layers(self) -> frozenset[int]:
        """The layers whose sparse attention computes its own selection."""
        return frozenset(L for L, layer in enumerate(self.d.layers) if isinstance(layer.attention, SparseMLA) and layer.attention.indexer.own)

    def _spec(self, make: Any, *args: Any, **kw: Any) -> Need:
        """The Need of ``make(self.tp, *args, **kw)``, a `targets` spec of the target's dispatch rows."""
        key = (make, args, tuple(sorted(kw.items())))
        if key not in self._memo:
            f = make(self.tp, *args, **kw)
            self._memo[key] = Need(f.name, f.id)
        return self._memo[key]

    def _row(self, operation: str, fmt: str) -> tuple[dispatch.Row | None, str | None]:
        """The target's dispatch row of ``operation`` on ``fmt`` in its mode, or None and why: no row, a refusing row, or a row
        that names no Definition."""
        arch = self.tp.sm_arch
        try:
            row = dispatch.dispatch(arch, operation, fmt, targets.mode_of(self.tp))
        except LookupError as e:
            return None, str(e)
        if row.kernel is None:
            return None, f"{operation} {fmt} on {arch}: {row.why}"
        if not (row.variants or row.calls):
            return None, f"{operation} {fmt} on {arch} runs {row.kernel}, whose dispatch row names no Definition"
        return row, None

    def _served(self, operation: str, fmt: str, variant: int, **statics: object) -> list[Need]:
        """The target's row of ``operation`` on ``fmt``: its calls, else its ``variant``, each at the row's kernel statics and those of
        ``statics`` it takes; where the target has no such row, the refusal naming it."""
        row, why = self._row(operation, fmt)
        if row is None:
            return [Need(operation, _id(fmt, **statics), why, "no")]
        fns, kernel = dispatch.kernel(row)
        given = {**statics, **kernel}
        return [self._bind(f, **{k: v for k, v in given.items() if k in f.statics})
                for f in tuple(dispatch.resolve(c) for c in row.calls) or (fns[variant],)]

    def _call(self, operation: str, fmt: str, **statics: object) -> Need:
        """The target's one call of ``operation`` on ``fmt`` at ``statics`` (`_served`), or the refusal naming it."""
        need, = self._served(operation, fmt, 0, **statics)
        return need

    def _sparse_mla(self, T: int, NS: int | None) -> Need:
        a = self._mla()
        return self._call("attention.sparse_mla", "fp8_kv", T=T, **({} if NS is None else {"NS": NS}), NH=a.NH, DR=a.R, DV=a.KVL,
                          SCALE=a.scale, OSCALE=MLA_K_SCALE)

    def _latent(self) -> Need:
        """The latent cache row of a token, in the target's cache layout."""
        a = self._mla()
        return self._call("attention.latent_cache", "fp8_kv", KVL=a.KVL, R=a.R, EPS=self.EPS)

    def _mqa_q(self) -> Need:
        """The decode query's quantisation for the target's sparse MLA."""
        a = self._mla()
        return self._call("attention.query_quant", "fp8_kv", NH=a.NH, NOPE=a.KVL, R=a.R, SCALE=Q_SCALE)

    def _index_q(self) -> Need:
        """The indexer query's quantisation and head weights."""
        a = self._mla()
        return self._call("indexer.query_quant", "fp8", H=a.indexer.heads, D=a.indexer.dim, ROPE=a.R)

    def _routed_quant(self) -> Need:
        """The routed experts' input quantisation."""
        return self._call("moe_experts.input_quant", "fp8_block128", K=self.H, G=128)

    def _ragged_mha(self, C: int, T: int) -> Need:
        """The ragged MHA of a prefill row over its first T new rows, or with C context rows over them and its context."""
        a = self._mla()
        heads = dict(NH=a.NH, DN=a.NOPE, DR=a.R, DV=a.VH, SCALE=a.scale)
        need, = self._served("attention.dense_prefill", "bf16", 1, C=C, T=T, **heads) if C else \
            self._served("attention.dense_prefill", "bf16", 0, T=T, LSE=False, **heads)
        return need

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
        """The tokens a pass of ``tokens`` rows launches its captured kernels at: the least capture size of at least that many,
        or that many past the largest (vLLM's dispatcher runs that step uncaptured)."""
        fits = [s for s in self.capture_sizes if s >= int(tokens)]
        return min(fits) if fits else int(tokens)

    def step(self, requests: Sequence[Request], launch: int) -> Counter[Need]:
        """One step at this rank -> each Need with its calls; ``launch`` is the step's launch (`launch`).  The target model's pass
        and each draft pass run every layer's blocks at their launch; then come each row's own calls of every layer of a pass,
        alike in every layer, counted once a pass; then the head.  Under sparse latent attention a request of more rows than the
        drafting width (k + 1: a prompt's chunk, a resume) is a prefill, which runs dense MHA where each of the step's prefill
        rows has at most TOPK keys and sparse MLA otherwise; a step whose prefills this does not count (`_refusal`) is refused,
        one gap a prefill, and counts nothing else, for every launch-wide count reads their rows."""
        prefills = [r for r in requests if r.rows > self.k + 1] if self.mla else []
        refused = self._refusal(prefills)
        if refused:
            return refused
        if any(r.kept is not None and not 1 <= r.kept <= r.drafts + 1 for r in requests):
            raise ValueError(f"kept rows {[r.kept for r in requests]} outside 1 to drafts + 1 ({[r.drafts for r in requests]})")
        need: Counter[Need] = Counter()

        def add(pairs: list[tuple[Need, int]], times: int = 1) -> None:
            for nd, n in pairs:
                if n:
                    need[nd] += n * times

        dense = bool(prefills) and max(r.start + r.rows for r in prefills) <= TOPK
        M, R, q = int(launch), sum(r.rows for r in requests), len(requests)
        keys = tuple(r.start + i + 1 for r in requests for i in range(r.rows))
        sparse = tuple(r.start + i + 1 for r in requests if r.rows <= self.k + 1 for i in range(r.rows)) if dense else keys
        first = _Pass(M, R, sparse, tuple((r.start, r.rows) for r in prefills) if dense else (), tuple((r.start, r.rows) for r in requests))
        add([*self._embed(M, R), (self._first_norm(M), M)])
        for layer, times in Counter(self.d.layers).items():
            add(self._layer(first, layer, own=True), times)
        draft = self.d.draft if self.k else ()
        if draft:
            later = _Pass(self.launch(q), q, tuple(self._continued(r) for r in requests), ())
            for layer in draft:
                add(self._draft_pass(first, layer, own=True))
                add(self._draft_pass(later, layer, own=False), self.k - 1)
        for attention, times in Counter(layer.attention for layer in self.d.layers).items():
            if isinstance(attention, Attention):
                add(self._gqa_rows(first, attention), times)
        if self.mla is not None:
            # vLLM's indexer scores nothing in a step of dense prefills alone, and the draft layer's scores every row, whose
            # selection its later passes read
            add(self._scores(keys), (len(self.indexer_layers) if sparse or not dense else 0) + len(draft))
            add(self._sparse(first.sparse, indexer=True) + self._ragged(first.dense), self.NL + len(draft))
            if draft:
                add(self._sparse(later.sparse, indexer=False), self.k - 1)
        add(self._head(requests))
        return need

    @staticmethod
    def _continued(r: Request) -> int | range:
        """The keys of the row a request's later draft passes continue from: its last kept row (a prompt's chunk, its last row), or
        the range of counts it may have where the advice does not state the rows kept."""
        if not r.drafts:
            return r.start + r.rows
        return r.start + r.rows - r.drafts - 1 + r.kept if r.kept is not None else range(r.start + 1, r.start + r.drafts + 2)

    def _refusal(self, prefills: Sequence[Request]) -> Counter[Need]:
        """The prefills of a step this does not count, one gap each: of dense MHA, where some prefills have context and some
        have none (`patterns.dsa_dense` binds neither mix), or where the target has no dense prefill row pinned at the model's heads."""
        if not prefills or self.mla is None:
            return Counter()
        a, ctx = self.mla, any(r.start for r in prefills)
        if max(r.start + r.rows for r in prefills) > TOPK:
            return Counter()
        row, why = self._row("attention.dense_prefill", "bf16")
        if ctx and not all(r.start for r in prefills):
            why = "dense prefills of which some have context and some none"
        elif row is not None and row.pinned is None:
            why = f"attention.dense_prefill bf16 on {self.tp.sm_arch} runs {row.kernel}, whose dispatch row pins no geometry"
        elif row is not None:
            G = dispatch.pinned(row)
            if (G["NH"], G["DN"], G["DR"], G["DV"]) != (a.NH, a.NOPE, a.R, a.VH):
                why = f"dense MHA at {a.NH} heads of {a.NOPE} + {a.R}, v {a.VH}, not the {row.kernel} row's"
        if why is None:
            return Counter()
        return Counter({Need("dsa-dense-prefill", _id("prefill", ROWS=r.rows, KEYS=r.start + r.rows), why, "no"): 1 for r in prefills})

    def shard(self) -> Need:
        """The embedding at this rank: its shard of the table, or at one rank the whole table."""
        from op_circuits.registry import b1, b1_tp2
        if self.world == 1:
            return self._bind(b1.Embedding, V=self.V, H=self.H)
        return self._bind(b1_tp2.EmbeddingShard, VS=self.VS, H=self.H, START=self.rank * self.VS)

    def _embed(self, rows: int, reduced: int) -> list[tuple[Need, int]]:
        """The embedding of ``rows`` rows and, past one rank, the all-reduce of ``reduced`` rows of its shards."""
        if self.world == 1:
            return [(self.shard(), rows)]
        from op_circuits.registry import b1_tp2
        f = b1_tp2.all_reduce(self.world, self.H)
        return [(self.shard(), rows), (Need(f.name, f.id), reduced)]

    def _rmsnorm(self, M: int) -> Need:
        return self._spec(targets.rmsnorm_spec, self.H, self.EPS, M)

    def _first_norm(self, M: int) -> Need:
        """Layer 0's input norm at a launch of M: at one rank, where the model fuses it, into the embedding's launch
        (`patterns.embedding.FusedEmbedNorm`)."""
        if self.world > 1 or not self.d.fused_embed_norm:
            return self._rmsnorm(M)
        from op_circuits.registry.dsa_norm import TritonBlockRMSNorm
        block = 1 << (self.H - 1).bit_length()
        if block not in EMBED_NORM_WARPS:
            return Need("fused-embed-norm", _id("embed-norm", N=self.H, BLOCK=block), "no recorded num_warps at this block", "at other statics")
        return self._bind(TritonBlockRMSNorm, N=self.H, BLOCK=block, WARPS=EMBED_NORM_WARPS[block], EPS=self.EPS)

    def _draft_pass(self, p: _Pass, layer: Layer, *, own: bool) -> list[tuple[Need, int]]:
        """One pass of the draft ``layer`` over ``p``: its embedding and eh-norm of the pass's rows, eh_proj and the input norm
        at its launch, and its decoder layer; ``own`` whether it computes its indexer (a later pass reuses its first's)."""
        from op_circuits.registry import mtp_draft
        block = 1 << (self.H - 1).bit_length()
        return [*self._embed(p.n, p.n),
                (self._bind(mtp_draft.MtpEhNorm, H=self.H, BLOCK=block, WARPS=EH_NORM_WARPS, EPS=self.EPS), p.n),
                *self._linear(p.M, 2 * self.H, self.H, "bf16"), (self._rmsnorm(p.M), p.M), *self._layer(p, layer, own=own)]

    def _layer(self, p: _Pass, layer: Layer, *, own: bool) -> list[tuple[Need, int]]:
        """A decoder layer over pass ``p``'s rows but each row's own calls (`_gqa_rows`, `_scores`, `_sparse`, `_ragged`); ``own``
        False where a later draft pass reuses its first pass's selection."""
        a = layer.attention
        attention = self._attention(p, own and a.indexer.own) if isinstance(a, SparseMLA) else self._gqa(p, a)
        return attention + self._fused_norm(p.M, p.n) + (self._moe(p.M) if isinstance(layer.ffn, MoE) else self._mlp(p.M))

    def _linear(self, M: int, K: int, N: int, fmt: str | None = None) -> list[tuple[Need, int]]:
        """A linear of M rows over [N, K] in ``fmt`` (None: the model's weights): block-FP8, or bf16 at the target's mode."""
        if (fmt or self.d.weights) != "bf16":
            return self._fp8_linear(M, K, N)
        return [(self._spec(targets.gemm_spec, K, N) if self.tp.batch_invariant else self._cublas(M, K, N), M)]

    def _gqa(self, p: _Pass, a: Attention) -> list[tuple[Need, int]]:
        """Grouped-query attention over pass ``p`` but each row's own call (`_gqa_rows`): the q/k/v projection, the rotation of
        each row's query and key heads and the output projection."""
        from op_circuits.registry import b1
        return [*self._linear(p.M, self.H, (a.NH + 2 * a.KVH) * a.D), (self._bind(b1.RoPE, NHEADS=a.NH, D=a.D), p.n),
                (self._bind(b1.RoPE, NHEADS=a.KVH, D=a.D), p.n), *self._linear(p.M, a.NH * a.D, self.H)]

    def _gqa_rows(self, p: _Pass, a: Attention) -> list[tuple[Need, int]]:
        """Each row's attention over its keys, at the launch's statics."""
        seqlen_q = max((n for _, n in p.requests), default=0)
        return [(self._spec(targets.attention_spec, start + i + 1, a.NH, a.KVH, a.D, seqlen_q, i, n), 1)
                for start, n in p.requests for i in range(n)]

    def _fp8_linear(self, M: int, K: int, N: int) -> list[tuple[Need, int]]:
        """The target's block-FP8 linear at a launch of M: its row's calls, or the variant its rule picks at M."""
        row, _ = self._row("linear", "fp8_block128")
        variant = dispatch.resolve(row.rule)(M) if row is not None and row.rule else 0
        return [(nd, M) for nd in self._served("linear", "fp8_block128", variant, K=K, N=N)]

    def _attention(self, p: _Pass, indexer: bool) -> list[tuple[Need, int]]:
        """A layer's sparse latent attention over pass ``p`` but each row's own calls: the projections at its launch, the latent
        row, the query and the indexer's projections of each row, the absorbed values of the rows sparse MLA reads, and its dense
        prefills' calls of the pass's rows."""
        from op_circuits.registry import dsa
        from op_circuits.registry.dsa_norm import DsaRMSNorm
        a, M, n = self._mla(), p.M, p.n
        NH, KVL, R, ix = a.NH, a.KVL, a.R, a.indexer
        out = [*self._linear(M, self.H, a.QL + KVL + R), *self._linear(M, a.QL, NH * (a.NOPE + R)), *self._linear(M, NH * a.VH, self.H),
               (self._kind("batched_gemm", B=NH, K=a.NOPE, N=KVL, DOT=self.dot), M),
               (self._bind(DsaRMSNorm, N=a.QL, EPS=self.EPS), n), (self._latent(), n), (self._mqa_q(), n),
               (self._kind("batched_gemm", B=NH, K=KVL, N=a.VH, DOT=self.dot), len(p.sparse))]
        if indexer:
            out += [*self._linear(M, a.QL, ix.heads * ix.dim), *self._linear(M, self.H, ix.dim + ix.heads, "bf16"),
                    (self._bind(dsa.DsaIndexerKRow, D=ix.dim, ROPE=R, EPS=INDEXER_K_EPS), n), (self._index_q(), n)]
        return out + self._dense(p) if p.dense else out

    def _mla(self) -> SparseMLA:
        assert self.mla is not None
        return self.mla

    def _scores(self, keys: tuple[int, ...]) -> list[tuple[Need, int]]:
        """The indexer's logits and top-k of rows of ``keys`` keys each: a row past TOPK selects its top-k at its class (its mask
        and the concentrator's settings for it)."""
        from op_circuits.registry import dsa, dsa_topk_mask
        memo, out = self._rows.setdefault("scores", {}), []
        for T in keys:
            calls = memo.get(T)
            if calls is None:
                N = long_row_keys(T, TOPK) if T > TOPK else 0
                calls = memo[T] = (self._logits(T), *(
                    (self._bind(dsa_topk_mask.DsaTopKRow, N=T, TOPK=TOPK), self._bind(dsa_topk_mask.DsaTopKMask, N=N, TOPK=TOPK),
                     self._bind(dsa_topk_mask.DsaButterflySettings, N=N, K=TOPK)) if N else (self._bind(dsa.DsaTopKShortRow, TOPK=TOPK),)))
            out += [(nd, 1) for nd in calls]
        return out

    def _logits(self, T: int) -> Need:
        """The target's indexer logits of one query over T keys."""
        ix = self._mla().indexer
        return self._call("indexer.logits", "fp8", N=T, H=ix.heads, D=ix.dim)

    def _sparse(self, keys: tuple[int | range, ...], *, indexer: bool) -> list[tuple[Need, int]]:
        """The TRT-LLM-gen sparse MLA of rows of ``keys`` keys each (a range of the counts a row may have where the advice does not
        state it), at the launch's CTA bound for that many rows, each row past TOPK reading its selected rows of the target's cache
        through the concentrator; where the target has no such row, its refusal alone."""
        from op_circuits.registry import dsa_topk_mask
        if not keys:
            return []
        row, _ = self._row("attention.sparse_mla", "fp8_kv")
        NS = dispatch.resolve(row.rule)(len(keys), sms=int(self.tp.num_sms), max_seq_len=TOPK, top_k=TOPK) if row and row.rule else None
        W, memo, out = self._mla().KVL + self._mla().R, self._rows.setdefault(("sparse", NS), {}), []
        for T in keys:
            if isinstance(T, range):
                out += self._unstated_keys(T, NS, indexer)
                continue
            calls = memo.get(T)
            if calls is None:
                N = long_row_keys(T, TOPK) if T > TOPK else 0
                rows = (self._bind(dsa_topk_mask.DsaButterflyRowsPad, T=T, N=N, K=TOPK, W=W, E=CACHE_BITS) if T < N else
                        self._bind(dsa_topk_mask.DsaButterflyRows, N=N, K=TOPK, W=W, E=CACHE_BITS),) if N else ()
                calls = memo[T] = (*(rows if row else ()), self._sparse_mla(min(T, TOPK), NS))
            out += [(nd, 1) for nd in calls]
        return out

    def _dense(self, p: _Pass) -> list[tuple[Need, int]]:
        """The dense MHA of pass ``p``'s prefills (`patterns.dsa_dense.DsaDensePrefill`) but each prefill row's own call
        (`_ragged`): q_pe's rotation of each of the pass's rows, kv_b_proj of the prefills' rows, and where the prefills have
        context its rows read back from the fp8 cache; beside them the other rows' absorbed query and its quantization
        (`patterns.dsa_decode_quant.DsaDecodeConcatQuant`)."""
        from op_circuits.registry.boolean_rope import RoPEHeadGptJV2
        a, S = self._mla(), len(p.sparse)
        NH, KVL, R = a.NH, a.KVL, a.R
        out = [(self._bind(RoPEHeadGptJV2, D=R), NH * p.n), *self._linear(sum(rows for _, rows in p.dense), KVL, NH * (a.NOPE + a.VH)),
               (self._call("attention.cache_dequant", "fp8_kv", N=KVL + R), sum(C for C, _ in p.dense))]
        if S:
            out += [(self._kind("batched_gemm", B=NH, K=a.NOPE, N=KVL, DOT=self.dot), S),
                    (self._call("attention.decode_quant", "fp8_kv", N=NH * (KVL + R)), S)]
        return out

    def _ragged(self, dense: tuple[tuple[int, int], ...]) -> list[tuple[Need, int]]:
        """Each dense prefill row's ragged MHA call over its first T new rows, or where the prefills have context (C rows each),
        over its context and them."""
        memo, out = self._rows.setdefault("ragged", {}), []
        for C, rows in dense:
            for T in range(1, rows + 1):
                nd = memo.get((C, T))
                if nd is None:
                    nd = memo[(C, T)] = self._ragged_mha(C, T)
                out.append((nd, 1))
        return out

    def _unstated_keys(self, keys: range, NS: int, indexer: bool) -> list[tuple[Need, int]]:
        """A row whose key count the advice does not state, one of ``keys``: its sparse MLA where that reads none of them (each
        count past TOPK), and a refusal in place of each call whose statics do."""
        if indexer:
            raise ValueError("a row that selects its own keys has a key count the advice states")
        why = "the rows a finishing request's sample kept (its emitted tokens stop at the finish)"
        what = _id("row", KEYS=f"{keys.start}..{keys.stop - 1}")
        out = [(Need("dsa-sparse-mla-rows", what, why, "at other statics"), 1)] if keys.stop - 1 > TOPK else []
        return out + [(self._sparse_mla(TOPK, NS) if keys.start > TOPK else
                       Need("sparse-mla", what, why, "at other statics"), 1)]

    def _cublas(self, M: int, K: int, N: int, phase: str = "linear") -> Need:
        """cuBLAS's bf16 GEMM of M rows at the route the target's card's device pin names (`patterns.cublas`); refused where the
        target names no card or its pin names no route."""
        from op_circuits.registry.bf16_gemm_check import (
            default_cublas_route,
        )
        row, why = self._row("linear" if phase == "linear" else "linear_f32out", "bf16")
        if row is None:
            return Need("cublas-bf16-gemm", _id(f"cublas-{phase}", K=K, N=N, M=M), why, "no")
        if self.tp.device_name is None:
            return Need("cublas-bf16-gemm", _id(f"cublas-{phase}", K=K, N=N, M=M), "the target names no card, whose device pin the route is",
                        "at other statics")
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
        """The MoE gate at a launch of M: the tier vLLM's `GateLinear` dispatches on the target's ``router_gemm`` kernel."""
        from op_circuits.registry.bf16_gemm_check import (
            CUBLAS_ROUTES,
            DEFAULT_LL_BF16_FMA,
        )
        memo = self._rows.setdefault("router", {})
        if M in memo:
            return memo[M]
        K, N = self.H, self._moe_block().E
        try:
            tier, st = targets.router_gemm_tier(self.tp, M, K, N)
        except targets.UnregisteredTarget as e:
            memo[M] = Need("router_linear", _id("bf16", K=K, N=N, M=M), str(e), "no")
            return memo[M]
        if tier == "cublas":
            # a shape with captured f32out routes of its own is a direct call, else `GateLinear`'s cuBLAS tier
            memo[M] = self._cublas(M, K, N, "f32out" if f"f32out {K} {N}" in CUBLAS_ROUTES["routes"] else "router")
        elif tier == "dotprod":
            memo[M] = self._kind("ll_bf16_dotprod", N=N, K=K, FMA=DEFAULT_LL_BF16_FMA, **st)
        else:
            memo[M] = self._kind("ll_bf16_splitk", N=N, K=K, DOT=self.dot, **st)
        return memo[M]

    def _fused_norm(self, M: int, n: int) -> list[tuple[Need, int]]:
        """A layer's two residual norms at a launch of M over n rows.  At one rank each is the fused add and norm of the launch's
        rows (`patterns.norms.CudaFusedAddRmsNorm`).  Past one rank, a launch FlashInfer's fused call takes (at most
        `tp_allreduce.fused_max_tokens` rows on the target's device) is the fused all-reduce norm of the n rows: the binding of
        the captured fused entries covering M at the target's device (`patterns.collectives.TpFusedAllReduceRmsNorm`),
        refused unless they name one.  A larger launch is the all-reduce of the n rows, then the fused add and norm of the
        launch's."""
        from op_circuits.registry import b1_tp2
        from op_circuits.registry import tp_allreduce as AR
        add_norm = self._spec(targets.rmsnorm_fused_spec, self.H, self.EPS, M=M)
        if self.world == 1:
            return [(add_norm, 2 * M)]
        if AR.fused_max_tokens(self.H, self.world, (self.tp.compute_capability, self.tp.num_sms)) >= M:
            return [(self._all_reduce_norm(M), 2 * n)]
        f = b1_tp2.all_reduce(self.world, self.H)
        return [(Need(f.name, f.id), 2 * n), (add_norm, 2 * M)]

    def _all_reduce_norm(self, M: int) -> Need:
        from op_circuits.registry import tp_allreduce as AR
        from op_circuits.registry import tp_allreduce_trtllm as TT
        device = AR.device_of(self.tp.compute_capability, self.tp.num_sms)
        bound = {(d, tuple(sorted(st.items()))) for d, st in (TT.fused_binding(c, self.world, M, self.H, self.EPS, device[1])
                                                               for c in AR.CAPTURED if c.route == "fused" and c.N == self.H
                                                               and c.lo <= M <= c.hi and c.device in (None, device))}
        if len(bound) != 1:
            return Need("fused-allreduce-rmsnorm", _id("allreduce-rmsnorm-fused", N=self.H, M=M),
                        f"no one captured fused binding at {device} ({len(bound)})", "at other statics")
        defn, statics = bound.pop()
        return self._bind(defn, **dict(statics))

    def _moe_block(self) -> MoE:
        assert self.moe is not None
        return self.moe

    def _routed(self) -> Need:
        """The target's routed experts of a block-FP8 MoE."""
        e = self._moe_block()
        return self._call("moe_experts", "fp8_block128", E=e.E, TOPK=e.topk, SCALE=e.scale, H=self.H, I=e.width)

    def _moe(self, M: int) -> list[tuple[Need, int]]:
        from op_circuits.registry import b1
        e = self._moe_block()
        return [(self._router(M), M), (self._routed(), M), (self._routed_quant(), M), *self._fp8_linear(M, self.H, 2 * e.width),
                (self._kind("silu_mul", I=e.width), M), *self._fp8_linear(M, e.width, self.H), (self._bind(b1.ResidualAdd, N=self.H), M)]

    def _mlp(self, M: int) -> list[tuple[Need, int]]:
        assert self.mlp is not None
        w = self.mlp.width
        return [*self._linear(M, self.H, 2 * w), (self._kind("silu_mul", I=w), M), *self._linear(M, w, self.H)]

    def _head(self, requests: Sequence[Request]) -> list[tuple[Need, int]]:
        """The LM head, gather and token select of the target's logits rows and of each draft pass's one row a request, and the
        verification of each drafting request's drafts; a request that does not sample greedily is refused its select."""
        from op_circuits.registry import b1, b1_tp2, spec
        q, k = len(requests), self.k
        logits = sum(r.drafts + 1 for r in requests)
        select = self._bind(b1.TokenSelect, V=self.V)
        out = self._linear(logits, self.H, self.VS, "bf16")
        if k:
            out += [(nd, k * q) for nd, _ in self._linear(q, self.H, self.VS, "bf16")] + [(select, k * q)]
        if self.world > 1:
            gather = b1_tp2.all_gather(self.world, self.VS)
            out.append((Need(gather.name, gather.id), logits + k * q))
        for r in requests:
            if not r.greedy:
                out.append((Need("token-select", _id("select-sampled", V=self.V, DRAFTS=r.drafts), "sampling under drafting", "no") if k else
                            Need("token-select", _id("select-sampled", V=self.V), "sampling other than greedy", "no"), r.drafts + 1))
                continue
            out.append((select, r.drafts + 1))
            if r.drafts:
                out.append((self._bind(spec.Accept, K=r.drafts), 1))
        return out
