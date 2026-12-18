"""The calls of one step of the served engine, emitted in the fold's order (`program.predict.served_wires`, whose
docstring says what a step's wires are)."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from verity.circuits.ops.prims import const

from .served_needs import (
    CACHE_BITS,
    EH_NORM_WARPS,
    INDEXER_K_EPS,
    Q_SCALE,
    TOPK,
    Need,
    ServedNeeds,
)
from .wiring_emit import (
    At,
    Emit,
    Lin,
    Place,
    Read,
    Rep,
    Row,
    Rows,
    Run,
    by_run,
    in_loop,
    per_row,
    pid,
)

__all__ = ["Shape", "Step"]

#: a carried value: what no call of the step wrote (the module's docstring says which)
H_ = ["h"]
#: the draft layer's calls whose fold hint carries their layer
DRAFT_LAYERED = frozenset({"eh_proj", "input_layernorm", "fused_qkv_a_proj", "wk_weights_proj", "q_b_proj", "W_UK_T", "wq_b",
                           "W_UV", "o_proj", "kv_b_proj", "post_attention_layernorm", "norm"})
#: the calls whose pattern attributes each of their rows to its position (the others are named with it where their rows
#: are the step's or its logits rows')
ATTRIBUTED = frozenset({"q_a_layernorm", "mqa_q", "indexer_q", "indexer_k", "mqa", "topk", "topk_mask", "topk_settings",
                        "sparse_mla_rows", "sparse_mla", "W_UV", "fused_allreduce_rms_norm", "gate", "routed", "all_reduce", "accept",
                        "all_gather"})
#: vLLM's VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD: a launch of at most this many rows runs its shared experts on the aux
#: stream, ahead of the routed experts' gate in the log; a larger one routes first
SHARED_STREAM_ROWS = 256
#: the card whose served kernels the step binds
SERVED_ARCH = "sm_103"
#: vLLM's k_scale of an MLA layer, which no checkpoint sets: the FP8 cache's bmm2 scale
MLA_K_SCALE = 1.0


@dataclass(frozen=True)
class Shape:
    """What fixes a step's wiring (`ServedWires.shape`): its launch and its later passes', each request's flags, whether the
    launch, the later launch and the request count are the step's rows or its logits rows, whether its attention is a
    dense prefill's, and how many groups of rows its indexer scores one after another (`ServedWires.groups`)."""
    launch: int
    later: int
    requests: tuple[tuple[bool, bool, bool, bool, bool, bool], ...]
    named: tuple[bool, bool, bool]
    dense: bool
    groups: int


class Step:
    """The calls of a step of one shape, emitted in the fold's order."""

    def __init__(self, served: ServedNeeds, fields: Mapping[str, tuple[int, int]], e: Emit, shape: Shape) -> None:
        s = self.s = served
        self.f, self.e, self.shape = fields, e, shape
        self.q = len(shape.requests)
        self.M, self.Mq = Lin.of("p0"), Lin.of("p1")
        from verity_vllm.definitions.registry import tp_allreduce as AR
        self.fused_max = AR.fused_max_tokens(s.H, s.world, (s.tp.compute_capability, s.tp.num_sms))
        self.unfused = s.world > 1 and shape.launch > self.fused_max
        self.cos = self.f["cos_sin"][0]
        self.eq = {"M": shape.named[0], "Mq": shape.named[1], "q": shape.named[2], "n": True}
        self.runs: list[Run] = []
        self.first: list[Lin] = []
        prefix = Lin()
        for r, (_, _, short, long, *_) in enumerate(shape.requests):
            start, rows = self.start(r), self.rows(r)
            self.first.append(prefix)
            cut = Lin(None, TOPK) - start
            if short:
                n = cut if long else rows
                self.runs.append(Run(r, Lin(), prefix, n, False))
                prefix = prefix + n
            if long and shape.groups > 1:
                G = Lin.of(f"p{4 + 3 * self.q}")
                for g in range(shape.groups):
                    self.runs.append(Run(r, G * g, prefix + G * g, G if g + 1 < shape.groups else rows - G * g, True))
                prefix = prefix + rows
            elif long:
                first = cut if short else Lin()
                self.runs.append(Run(r, first, prefix, rows - first, True))
                prefix = prefix + rows - first
        self.R = prefix
        self.logits = sum(s.k + 1 if d else 1 for d, *_ in shape.requests)

    # the step's parameters (`ServedWires.params`)
    def start(self, r: int) -> Lin:
        return Lin.of(f"p{4 + 3 * r}")

    def rows(self, r: int) -> Lin:
        return Lin.of(f"p{5 + 3 * r}")

    def cont(self, r: int) -> Lin:
        """The index in its request of the row request r's later draft passes continue from."""
        return Lin.of(f"p{6 + 3 * r}") - 1

    def keys(self, row: Row) -> Lin:
        return self.start(row.run.r) + row.j + 1

    def flag(self, r: int, name: str) -> bool:
        return self.shape.requests[r][("drafts", "hist", "short", "long", "one", "cont_long").index(name)]

    def row(self, r: int, j: Lin) -> Row:
        """Row j of request r, in the run that holds it (j a row's index in its request, with its kind known)."""
        runs = [x for x in self.runs if x.r == r]
        if len(runs) == 1:
            return Row(runs[0], j - runs[0].first)
        long = self.flag(r, "cont_long")
        kind = [x for x in runs if x.long == long]
        run = kind[0] if j == 0 else kind[-1]
        return Row(run, j - run.first)

    def rope(self, pos: Lin) -> tuple:
        return ("wx", self.cos + pos * self.s.mla.R, self.s.mla.R)

    def w(self, path: str, more: int = 0) -> tuple:
        base, leaves = self.f[path]
        return ("w", base, leaves, (), more)

    def grid(self, base: int, N: int, K: int) -> tuple:
        """TRT-LLM's shuffled BlockMajorK expert stack [E, N, K] at ``base`` as the routed experts read it."""
        E = self.s.moe.E
        return ("w", base, E * N * K, ("grid", 128, 1, ((K // 128, 128 * N), (2, 1024), (8, 128), (N // 16, 2048), (E, N * K))), 0)

    def ring(self, at: At, n: int, merged: bool) -> tuple:
        return ("ring", Read(at, 0, n), n, merged)

    def tee(self, op: str, rows: str, real: bool = True) -> str:
        """``t=N/`` where the fold names a call with its row's position: its pattern attributes its rows (``real``: a row of
        the pass, not its launch's padding), or its row count (``rows``: the launch M, the later launch Mq, one a request q,
        the pass's n) is the step's rows' or its logits rows'."""
        return "t=N/" if (real and op.split("[")[0] in ATTRIBUTED) or self.eq[rows] else ""

    # calls over a pass's rows
    def wide(self, did: str, site: str, *ops: Sequence[Any], count: Lin | int) -> Place:
        return per_row(self.e.call(did, site, *ops, count=count))

    def padded(self, did: str, site: Callable[[bool], str], real: Lin | int, count: Lin | int,
               ops: Callable[[bool], Sequence[Sequence[Any]]]) -> Place:
        """``count`` calls, the first ``real`` the pass's rows and the rest its launch's padding rows, with their sites and
        operands (``site(pad)``, ``ops(pad)``, each read of a call of the pass's rows read at the call's row 0)."""
        at = self.e.call(did, site(False), *ops(False), count=real)
        pad = [[Read(x.at + real, x.base, x.count, x.shape) if isinstance(x, Read) else x for x in op] for op in ops(True)]
        self.e.call(did, site(True), *pad, count=Lin.of(count) - real)
        return per_row(at)

    def looped(self, runs: Sequence[Run], body: Callable[[Row], list[At]], peel: bool = False) -> list[Place]:
        """The calls ``body`` states of a row, for each row of ``runs``, a loop a run (``peel``: the first run's first row
        stated apart, its calls after its first where the loop's would be): the place of each call ``body`` returns."""
        places: list[dict[Run, Callable[[Lin], At]]] = []

        def loop(run: Run, shift: int) -> None:
            got: list[At] = []

            def one() -> None:
                ats = body(Row(run, Lin.of("i") + shift))
                if not self.e.measuring:
                    got[:] = ats
            self.e.each(run.count - shift, one)
            while len(places) < len(got):
                places.append({})
            for k, at in enumerate(got):
                places[k][run] = lambda i, at=at: At(at.sec, at.pos.sub("i", i - shift))
        for n, run in enumerate(runs):
            if peel and n == 0:
                body(Row(run, Lin()))
                loop(run, 1)
            else:
                loop(run, 0)
        return [in_loop(p) for p in places]

    # Definitions
    def ids(self) -> None:
        from verity_vllm.definitions.registry import (
            b1,
            b1_tp2,
            dsa,
            dsa_ds_mla,
            dsa_e4m3,
            dsa_topk_mask,
            mtp_draft,
            spec,
            trtllm_moe_routed,
        )
        from verity_vllm.definitions.registry import cuda_rmsnorm as C
        from verity_vllm.definitions.registry import deepgemm as DG
        from verity_vllm.definitions.registry.boolean_rope import RoPEHeadGptJV2
        from verity_vllm.definitions.registry.dsa_norm import DsaRMSNorm
        from verity_vllm.program.frontend import dispatch as dp
        from verity_vllm.program.frontend.targets import row_statics
        s, b = self.s, self.s._bind
        H, W = s.H, s.mla.KVL + s.mla.R
        self.quant = {K: pid(b(DG.Fp8GroupQuantUe8m0Byte, K=K)) for K in (H, s.mla.QL, s.mla.KVL, s.mla.NH * s.mla.VH, s.mlp.width, s.moe.width)}
        self.mm: Callable[[int, int], str] = lambda K, N: pid(b(DG.ScaledMmMxf8Rows, K=K, N=N))
        self.shard = pid(s.shard(), **({"START": f"{s.VS}*r"} if "START=" in s.shard().id else {}))
        if s.world > 1:
            ar = b1_tp2.all_reduce(s.world, H)
            self.all_reduce = pid(Need(ar.name, ar.id))
            g = b1_tp2.all_gather(s.world, s.VS)
            self.gather = pid(Need(g.name, g.id))
        self.rms = lambda M: pid(s._rmsnorm(M))
        self.first_norm = lambda M: pid(s._first_norm(M))
        self.arn = lambda M: pid(s._all_reduce_norm(M))
        self.add_norm = lambda M: pid(b(C.RMSNormFusedCudaVector8, N=H, EPS=s.EPS, BLOCK=C.launch_block(M, H, fused=True)))
        self.rope_head = pid(b(RoPEHeadGptJV2, D=s.mla.R))
        ragged, sparse = (dp.dispatch(SERVED_ARCH, *k, "default") for k in (("attention.dense_prefill", "bf16"),
                                                                             ("attention.sparse_mla", "fp8_kv")))
        heads = dict(NH=s.mla.NH, DR=s.mla.R, SCALE=s.mla.scale)
        self.ragged = lambda T: pid(b(dp.resolve(ragged.variants[0]), T=1, LSE=False, DN=s.mla.NOPE, DV=s.mla.VH, **heads,
                                      **row_statics(ragged)), T=T)
        self.cublas = lambda M, K, N: pid(s._cublas(M, K, N))
        self.router = lambda M: pid(s._router(M))
        self.dsa_rms = pid(b(DsaRMSNorm, N=s.mla.QL, EPS=s.EPS))
        self.latent = pid(b(dsa_ds_mla.DsaLatentRowFp8, KVL=s.mla.KVL, R=s.mla.R, EPS=s.EPS))
        self.k_row = pid(b(dsa.DsaIndexerKRow, D=s.mla.indexer.dim, ROPE=s.mla.R, EPS=INDEXER_K_EPS))
        self.mqa_q = pid(b(dsa_e4m3.DsaMqaQCuteDsl, NH=s.mla.NH, NOPE=s.mla.KVL, R=s.mla.R, SCALE=Q_SCALE))
        self.index_q = pid(b(dsa_e4m3.DsaIndexerQCuteDsl, H=s.mla.indexer.heads, D=s.mla.indexer.dim, ROPE=s.mla.R))
        self.uk = pid(s._kind("batched_gemm", B=s.mla.NH, K=s.mla.NOPE, N=s.mla.KVL, DOT=s.dot))
        self.uv = pid(s._kind("batched_gemm", B=s.mla.NH, K=s.mla.KVL, N=s.mla.VH, DOT=s.dot))
        long_ = TOPK + 1
        self.logits_of = lambda T: pid(b(dsa.DsaMqaLogitsBlackwell, N=long_, H=s.mla.indexer.heads, D=s.mla.indexer.dim), N=T)
        self.topk = lambda T: pid(b(dsa_topk_mask.DsaTopKRow, N=long_, TOPK=TOPK), N=T)
        self.short = pid(b(dsa.DsaTopKShortRow, TOPK=TOPK))
        self.mask = lambda N: pid(b(dsa_topk_mask.DsaTopKMask, N=2 * TOPK, TOPK=TOPK), N=N)
        self.settings = lambda N: pid(b(dsa_topk_mask.DsaButterflySettings, N=2 * TOPK, K=TOPK), N=N)
        self.rows_pad = lambda T, N: pid(b(dsa_topk_mask.DsaButterflyRowsPad, T=long_, N=2 * TOPK, K=TOPK, W=W, E=CACHE_BITS), T=T, N=N)
        self.rows_full = lambda N: pid(b(dsa_topk_mask.DsaButterflyRows, N=2 * TOPK, K=TOPK, W=W, E=CACHE_BITS), N=N)
        self.sparse = lambda T, NS: pid(b(dp.resolve(sparse.variants[0]), T=TOPK, NS=1, DV=s.mla.KVL, OSCALE=MLA_K_SCALE, **heads,
                                          **row_statics(sparse)), T=T, NS=NS)
        self.silu = {width: pid(s._kind("silu_mul", I=width)) for width in (s.mlp.width, s.moe.width)}
        self.routed_quant = pid(b(DG.Fp8GroupQuantUe8m0, K=H, G=128))
        self.moe = pid(b(trtllm_moe_routed.MoeFfnTrtllm, E=s.moe.E, TOPK=s.moe.topk, SCALE=s.moe.scale, H=H, I=s.moe.width))
        self.res_add = pid(b(b1.ResidualAdd, N=H))
        self.select = pid(b(b1.TokenSelect, V=s.V))
        self.accept = pid(b(spec.Accept, K=s.k))
        block = 1 << (H - 1).bit_length()
        self.eh_norm = pid(b(mtp_draft.MtpEhNorm, H=H, BLOCK=block, WARPS=EH_NORM_WARPS, EPS=s.EPS))
        self.eh_site = f"t=N/layers.{s.NL}/eh_norm" if s.world > 1 else "t=N/eh_norm"
        self.pad32 = const(32, 0xFFFFFFFF).id
        self.pad8 = const(8, 0).id
        self.len32 = lambda e: const(32, 0).id.replace("0" * 8, f"$h8({e.text()})")
        self.pos = lambda e: const(64, 0).id.replace("0" * 16, f"$h16({e.text()})")

    @staticmethod
    def cls(T: Lin) -> str:
        """The class of a row of T keys past TOPK: T rounded up to a multiple of TOPK."""
        return f"-(-({T.text()})//{TOPK})*{TOPK}"

    def build(self) -> None:
        s, e, shape, M, R = self.s, self.e, self.shape, self.M, self.R
        self.ids()
        H = s.H
        e.section()
        first: At | None = None
        for r in range(self.q):
            at = e.call(self.shard, f"{self.tee('embed_tokens', 'M')}embed_tokens",
                        [H_] if self.flag(r, "drafts") else [["p", "prompt_N", 1, []]], [self.w("embed")], count=self.rows(r))
            first = first or at
        assert first is not None
        e.call(self.shard, "embed_tokens", [H_], [self.w("embed")], count=M - R)
        ar = self.reduce(per_row(first), H, lambda r: "t=N/all_reduce", self.rows, lambda r: self.flag(r, "one"))
        out, resid, sel = ar, (ar, 0, s.world == 1), None
        indexers = sorted(s.indexer_layers)
        for L in range(s.NL):
            e.section()
            path = f"dense_layers.{L}" if s.d.first_moe > L else f"layers.{L - s.d.first_moe}"
            ix = f"indexers.{indexers.index(L)}" if L in s.indexer_layers else None

            def site(op: str, rows: str = "M", real: bool = True, L: int = L) -> str:
                return f"{self.tee(op, rows, real)}layers.$({e.arg('layer', L)})/{op}"

            def wf(name: str, path: str = path) -> tuple:
                return self.w(f"{path}.{name}")

            def iwf(name: str, ix: str | None = ix) -> tuple:
                return self.w(f"{ix}.{name}")
            if L == 0 and s.world == 1:
                x = self.wide(self.first_norm(shape.launch), f"{self.tee('input_layernorm', 'M')}input_layernorm",
                              [Read(ar(self.row0()), 0, H)], [wf("ln1")], count=M)
                real: Lin = M
            elif L == 0:
                x = self.padded(self.rms(shape.launch), lambda pad: site("input_layernorm"), R, M,
                                lambda pad: [[H_] if pad else [Read(ar(self.row0()), 0, H)], [wf("ln1")]])
                real = M
            else:
                x = self.reduce_norm(out, resid, wf("ln1"), site, "input_layernorm")
                real = M if self.unfused or s.world == 1 else R
                resid = (x, H, True)
            got = self.attention(x, real, site, wf, iwf if ix else None, sel)
            sel = got["sel"]
            post = self.reduce_norm(got["o"], resid, wf("ln2"), site, "post_attention_layernorm")
            out = self.moe_ffn(post, R, M, shape.launch, site, wf) if s.d.first_moe <= L else self.mlp(post, site, wf)
            resid = (post, H, True)
        e.section()
        fin = self.reduce_norm(out, resid, self.w("norm"), lambda op, rows="M", real=True: f"{self.tee(op, rows, real)}{op}", "norm")
        lm = []
        for r in range(self.q):
            last = self.first[r] + (0 if self.flag(r, "drafts") else self.rows(r) - 1)
            lm.append(e.call(self.cublas(self.logits, H, s.VS), "t=N/lm_head", [Read(fin(self.row0()) + last, 0, H)],
                             [self.w("lm_head")], count=s.k + 1 if self.flag(r, "drafts") else 1))
        ag = [e.call(self.gather, "t=N/all_gather", [self.ring(lm[r], s.VS, not self.flag(r, "drafts"))],
                     count=s.k + 1 if self.flag(r, "drafts") else 1) if s.world > 1 else lm[r] for r in range(self.q)]
        bonus = [e.call(self.select, "t=N/argmax", [Read(ag[r] + (s.k if self.flag(r, "drafts") else 0), 0, s.V)]) for r in range(self.q)]
        drafts = {r: e.call(self.select, "t=N/argmax", [Read(ag[r], 0, s.V)], count=s.k) for r in range(self.q) if self.flag(r, "drafts")}
        for r, at in drafts.items():
            e.call(self.accept, "t=N/accept", [H_], [*(Read(at + j, 0, 1) for j in range(s.k)), Read(bonus[r], 0, 1)])
        prev = self.first_draft(fin)
        for p in range(2, s.k + 1):
            prev = self.later_draft(p, prev)

    def row0(self) -> Row:
        """The pass's first row, from which a call of the pass's rows a row reads its row's input."""
        return Row(self.runs[0], Lin())

    def reduce(self, src: Place, n: int, site: Callable[[int], str], rows: Callable[[int], Lin | int],
               one: Callable[[int], bool], first: Callable[[int], Lin] | None = None) -> Place:
        """The all-reduce of each row of ``src`` (``rows(r)`` a request, from row ``first(r)`` of the pass), a request's peers'
        parts one where it has one row; at one rank ``src`` itself."""
        if self.s.world == 1:
            return src
        start = None
        for r in range(self.q):
            g = self.first[r] if first is None else first(r)
            at = self.e.call(self.all_reduce, site(r), [self.ring(src(self.row0()) + g, n, one(r))], count=rows(r))
            start = start or at
        assert start is not None
        return per_row(start)

    def reduce_norm(self, src: Place, resid: tuple[Place, int, bool], weight: tuple, site: Callable[..., str], name: str,
                    later: bool = False) -> Place:
        """The residual norm ``name`` of each row of the pass (``later``: one a request) over the all-reduce of ``src`` and
        the residual ``resid`` (its place, first leaf, and whether it has its launch's padding rows): fused where the launch
        is at most the fused call's, else the all-reduce of the pass's rows and the add and norm of the launch's."""
        H, z = self.s.H, self.row0()
        launch = self.shape.later if later else self.shape.launch
        if self.s.world == 1:
            place, base, _ = resid
            return self.wide(self.add_norm(launch), site(name, "Mq" if later else "M"), [Read(src(z), 0, H)], [Read(place(z), base, H)],
                             [weight], count=self.Mq if later else self.M)
        if not later and self.unfused:
            ar = self.reduce(src, H, lambda r: site("all_reduce", "n"), self.rows, lambda r: self.flag(r, "one"))
            place, base, full = resid
            return self.padded(self.add_norm(launch), lambda pad: site(name, "M"), self.R, self.M,
                               lambda pad: [[H_] if pad else [Read(ar(z), 0, H)], [H_] if pad and not full else [Read(place(z), base, H)],
                                            [weight]])
        start = None
        for r in range(self.q):
            g = Lin(None, r) if later else self.first[r]
            at = self.e.call(self.arn(launch), site("fused_allreduce_rms_norm", "n"),
                             [self.ring(src(z) + g, H, later or self.flag(r, "one"))], [Read(resid[0](z) + g, resid[1], H)], [weight],
                             count=1 if later else self.rows(r))
            start = start or at
        assert start is not None
        return per_row(start)

    def attention(self, x: Place, real: Lin, site: Callable[..., str], wf: Callable[[str], Any], iwf: Callable[[str], Any] | None,
                  sel: Any, draft: bool = False) -> dict[str, Any]:
        """A layer's attention over a pass at the step's launch (the target's, the first draft pass's), its first ``real``
        rows of ``x`` the pass's calls', each row selecting its keys (``iwf``: its indexer's weights) or reading the
        selection ``sel`` its indexer layer made; in a dense prefill the target's layers select none and every row attends
        to all its keys (`dense_rows`)."""
        s, e, M, R, launch = self.s, self.e, self.M, self.R, self.shape.launch
        H, QL, KVL, RD, NOPE, NH, IH, ID = s.H, s.mla.QL, s.mla.KVL, s.mla.R, s.mla.NOPE, s.mla.NH, s.mla.indexer.heads, s.mla.indexer.dim
        W = KVL + RD
        runs, z = self.runs, self.row0()
        q8 = self.padded(self.quant[H], lambda pad: site("fp8_quant"), real, M, lambda pad: [[H_] if pad else [Read(x(z), 0, H)]])
        qkv = self.wide(self.mm(H, QL + W), site("fused_qkv_a_proj"), [Read(q8(z), 0, H)], [Read(q8(z), H, H // 128)],
                        [wf("qkv_a_w")], [wf("qkv_a_ws")], count=M)
        if iwf:
            wk = self.padded(self.cublas(launch, H, ID + IH), lambda pad: site("wk_weights_proj"), real, M,
                             lambda pad: [[H_] if pad else [Read(x(z), 0, H)], [iwf("wk_w")]])
        qa = self.wide(self.dsa_rms, site("q_a_layernorm", "n"), [Read(qkv(z), 0, QL)], [wf("q_a_ln")], count=R)
        lat = self.looped(runs, lambda row: [e.call(self.latent, site("kv_a_layernorm", "n"), [Read(qkv(row), QL, W)], [wf("kv_a_ln")],
                                                    [self.rope(self.keys(row) - 1)], [wf("k_scale")])])[0]
        if iwf:
            ik = self.looped(runs, lambda row: [e.call(self.k_row, site("indexer_k", "n"), [Read(wk(row), 0, ID)], [iwf("k_norm_w")],
                                                       [iwf("k_norm_b")], [self.rope(self.keys(row) - 1)])])[0]
        qq = self.padded(self.quant[QL], lambda pad: site("fp8_quant"), R, M, lambda pad: [[H_] if pad else [Read(qa(z), 0, QL)]])
        qb = self.wide(self.mm(QL, NH * (NOPE + RD)), site("q_b_proj"), [Read(qq(z), 0, QL)], [Read(qq(z), QL, QL // 128)],
                       [wf("q_b_w")], [wf("q_b_ws")], count=M)
        uk = self.wide(self.uk, site("W_UK_T"), [Read(qb(z), 0, NH * NOPE, (NOPE, NOPE + RD, 1))],
                       self.heads_of(wf, "w_uk_t", NOPE, KVL), count=M)
        if iwf:
            iq8 = self.padded(self.quant[QL], lambda pad: site("fp8_quant"), R, M, lambda pad: [[H_] if pad else [Read(qa(z), 0, QL)]])
            iqb = self.wide(self.mm(QL, IH * ID), site("wq_b"), [Read(iq8(z), 0, QL)], [Read(iq8(z), QL, QL // 128)],
                            [iwf("wq_b_w")], [iwf("wq_b_ws")], count=M)
        mq = self.looped(runs, lambda row: [e.call(self.mqa_q, site("mqa_q", "n"), [Read(uk(row), 0, NH * KVL)],
                                                   [Read(qb(row), NOPE, NH * RD, (RD, NOPE + RD, 1))], [self.rope(self.keys(row) - 1)])])[0]
        if iwf:
            iq = self.looped(runs, lambda row: [e.call(self.index_q, site("indexer_q", "n"), [Read(iqb(row), 0, IH * ID)],
                                                       [self.rope(self.keys(row) - 1)], [Read(wk(row), ID, IH)])])[0]

            def logits(row: Row) -> list[At]:
                hist = [H_] if self.flag(row.run.r, "hist") else []
                head = ik(Row(row.run, row.i - row.j))
                T = self.keys(row)
                return [e.call(self.logits_of(T), site("mqa[t=N]", "n"), [Read(iq(row), 0, IH * ID)], [Read(iq(row), IH * ID, IH)],
                               [*hist, Rows(head, row.j + 1, 0, ID)], [*hist, Rows(head, row.j + 1, ID, 1)])]
            if draft or not self.shape.dense:
                chosen: dict[Run, Place] = {}
                for group in [[x] for x in runs] if self.shape.groups > 1 else [runs]:
                    chosen.update(self.select_keys(self.looped(group, logits)[0], site, group))
                sel = by_run(chosen)
        if self.shape.dense:
            o = self.out_proj(self.dense_rows(qb, lat, site, wf, draft), runs, R, M, site, wf, absorbed=False)
        else:
            o = self.out_proj(self.sparse_rows(mq, lat, sel, site), runs, R, M, site, wf)
        return {"o": o, "sel": sel, "lat": lat}

    def dense_rows(self, qb: Place, lat: Place, site: Callable[..., str], wf: Callable[[str], Any], draft: bool) -> Place:
        """A dense prefill's attention: each row's rotated query heads, the prompt's keys and values (kv_b_proj of its latent
        rows), and each row's ragged MHA over its rows so far, oldest first."""
        s, e, z = self.s, self.e, self.row0()
        KVL, RD, NOPE, NH, VH = s.mla.KVL, s.mla.R, s.mla.NOPE, s.mla.NH, s.mla.VH
        pe = [self.looped(self.runs, lambda row, h=h: [
            e.call(self.rope_head, f"t=N/layers.0/q_pe[h={h}]" if draft else site(f"q_pe[h={h}]", "n"),
                   [Read(qb(row), h * (NOPE + RD) + NOPE, RD)], [self.rope(self.keys(row) - 1)])])[0] for h in range(NH)]
        kq = self.wide(self.quant[KVL], site("fp8_quant", "n"), [Read(lat(z), 0, KVL)], count=self.R)
        kv = self.wide(self.mm(KVL, NH * (NOPE + VH)), site("kv_b_proj", "n"), [Read(kq(z), 0, KVL)], [Read(kq(z), KVL, KVL // 128)],
                       [wf("kv_b_w")], [wf("kv_b_ws")], count=self.R)

        def one(row: Row) -> list[At]:
            key = self.row(row.run.r, Lin.of("j"))
            q = [x for h in range(NH) for x in (Read(qb(row), h * (NOPE + RD), NOPE), Read(pe[h](row), 0, RD))]
            k = [x for h in range(NH) for x in (Read(kv(key), h * (NOPE + VH), NOPE), Read(lat(key), KVL, RD))]
            v = [Read(kv(key), NOPE, NH * VH, (VH, NOPE + VH, 1))]
            T = self.keys(row)
            return [e.call(self.ragged(T), site(f"dense_mha[T=$({T.text()})]", "n"), q, [Rep(row.j + 1, k)], [Rep(row.j + 1, v)])]
        return self.looped(self.runs, one)[0]

    def select_keys(self, lg: Place, site: Callable[..., str], runs: Sequence[Run]) -> dict[Run, Place]:
        """Each row of ``runs`` (rows the indexer scores at once)' top-k of its logits: a row of at most TOPK keys its length's
        shortcut, a row past it its mask over its class (its keys past its own the pad, stated at the first such row) and
        the concentrator's settings for it; the settings' place by run."""
        e = self.e
        pad: list[At] = []

        def long_(row: Row) -> list[At]:
            T = self.keys(row)
            N = self.cls(T)
            e.call(self.topk(T), site("topk[t=N]", "n"), [Read(lg(row), 0, T)])
            if not pad:
                pad.append(e.call(self.pad32, "t=N/topk_mask[t=N]/pad"))
            mk = e.call(self.mask(N), site("topk_mask[t=N]", "n"), [Read(lg(row), 0, T), Read(pad[0], 0, f"{N}-({T.text()})", (1, 0, 0))])
            return [e.call(self.settings(N), site("topk_settings[t=N]", "n"), [Read(mk, 0, N)])]

        def short(row: Row) -> list[At]:
            n = e.call(self.len32(self.keys(row)), "t=N/topk[t=N]/len")
            e.call(self.short, site("topk[t=N]", "n"), [Read(n, 0, 1)])
            return []
        places: dict[Run, Place] = {}
        for run in runs:
            if run.long:
                places[run] = self.looped([run], long_, peel=not pad)[0]
            else:
                self.looped([run], short)
        return places

    def sparse_rows(self, mq: Place, lat: Place, sel: Any, site: Callable[..., str]) -> Place:
        """Each row's sparse MLA over its keys: a row of at most TOPK keys over its rows of the cache, a row past it over the
        TOPK rows the concentrator routes from its class at the settings ``sel`` (padded past its keys)."""
        e, s = self.e, self.s
        KVL, RD, NH = s.mla.KVL, s.mla.R, s.mla.NH
        W = KVL + RD
        NS = Lin.of("p2")
        pad: list[At] = []

        def one(row: Row) -> list[At]:
            T = self.keys(row)
            hist = [H_] if self.flag(row.run.r, "hist") else []
            mine = Rows(lat(Row(row.run, row.i - row.j)), row.j + 1, W, W)
            if row.run.long:
                rp = self.concentrate(T, sel(row), [*hist, mine], pad[0], lambda: site("sparse_mla_rows[t=N]", "n"))
                read: list[Any] = [Read(rp, 0, TOPK * W)]
                Tn: Lin | int = TOPK
            else:
                read, Tn = [*hist, mine], T
            return [e.call(self.sparse(Tn, NS), site(f"sparse_mla[t=N,ctas=$({NS.text()})]", "n"),
                           [Read(mq(row), 0, NH * KVL, (KVL, W, 1))], [Read(mq(row), KVL, NH * RD, (RD, W, 1))], read)]
        places: dict[Run, Place] = {}
        for run in self.runs:
            if run.long and not pad:
                pad.append(e.call(self.pad8, "t=N/sparse_mla_rows[t=N]/pad"))
            places[run] = self.looped([run], one)[0]
        return by_run(places)

    def concentrate(self, T: Lin, settings: At, rows: list, pad: At, site: Callable[[], str]) -> At:
        """The TOPK rows the concentrator routes at ``settings`` from a row of T keys' class: its ``rows`` padded to the class
        with ``pad``'s, or unpadded where T fills it."""
        e, W = self.e, self.s.mla.KVL + self.s.mla.R
        N = self.cls(T)
        sw = Read(settings, 0, f"sw({N},{TOPK})")
        at = At(e.sec, e.n)
        e.cond(f"({T.text()})%{TOPK}",
               lambda: e.call(self.rows_pad(T, N), site(), [sw], rows, [Read(pad, 0, f"({N}-({T.text()}))*{W}", (1, 0, 0))]),
               lambda: e.call(self.rows_full(N), site(), [sw], rows))
        return at

    def heads_of(self, wf: Callable[[str], Any], name: str, K: int, N: int) -> list:
        w = wf(name)
        return [("w", w[1], K * N, (K, 1, N), h * K * N) for h in range(self.s.mla.NH)]

    def out_proj(self, sp: Place, runs: Sequence[Run], n: Lin | int, M: Lin, site: Callable[..., str],
                 wf: Callable[[str], Any], uv_rows: str = "n", absorbed: bool = True) -> Place:
        """The values of a pass's n rows (``absorbed``: the attention's latent output through W_UV), and o_proj at its launch
        M (its padding rows' quant reads carried values)."""
        s, e = self.s, self.e
        HV = s.mla.NH * s.mla.VH
        uv = self.looped(runs, lambda row: [e.call(self.uv, site("W_UV", uv_rows), [Read(sp(row), 0, s.mla.NH * s.mla.KVL)],
                                                   self.heads_of(wf, "w_uv", s.mla.KVL, s.mla.VH))])[0] if absorbed else sp
        z = Row(runs[0], Lin())
        oq = self.padded(self.quant[HV], lambda pad: site("fp8_quant", "Mq" if M is self.Mq else "M"), n, M,
                         lambda pad: [[H_] if pad else [Read(uv(z), 0, HV)]])
        return self.wide(self.mm(HV, s.H), site("o_proj", "Mq" if M is self.Mq else "M"), [Read(oq(z), 0, HV)], [Read(oq(z), HV, HV // 128)],
                         [wf("o_w")], [wf("o_ws")], count=M)

    def mlp(self, post: Place, site: Callable[..., str], wf: Callable[[str], Any]) -> Place:
        s, H, mid, M, z = self.s, self.s.H, self.s.mlp.width, self.M, self.row0()
        q8 = self.padded(self.quant[H], lambda pad: site("fp8_quant"), self.R, M,
                         lambda pad: [[H_] if pad and not (self.unfused or s.world == 1) else [Read(post(z), 0, H)]])
        gu = self.wide(self.mm(H, 2 * mid), site("gate_up_proj"), [Read(q8(z), 0, H)], [Read(q8(z), H, H // 128)], [wf("gate_up_w")],
                       [wf("gate_up_ws")], count=M)
        si = self.wide(self.silu[mid], site("silu_and_mul"), [Read(gu(z), 0, 2 * mid)], count=M)
        sq = self.wide(self.quant[mid], site("fp8_quant"), [Read(si(z), 0, mid)], count=M)
        return self.wide(self.mm(mid, s.H), site("down_proj"), [Read(sq(z), 0, mid)], [Read(sq(z), mid, mid // 128)], [wf("down_w")],
                         [wf("down_ws")], count=M)

    def moe_ffn(self, post: Place, n: Lin | int, M: Lin, launch: int, site: Callable[..., str], wf: Callable[[str], Any]) -> Place:
        """The shared and routed experts of a pass's n rows at its launch M (``launch`` its value): the calls of the launch
        whose input is a call of the pass's rows read carried values in its padding rows (a launch past the fused norm's
        normalizes its padding rows too, as one rank does every launch's); a launch past `SHARED_STREAM_ROWS` routes its rows
        before its shared experts."""
        H, SI, E, z = self.s.H, self.s.moe.width, self.s.moe.E, self.row0()
        rows = "Mq" if M is self.Mq else "M"
        full = self.s.world == 1 or self.unfused and M is not self.Mq

        def first(pad: bool) -> list:
            return [H_] if pad and not full else [Read(post(z), 0, H)]

        def gate() -> Place:
            return self.padded(self.router(launch), lambda pad: site("gate", rows, not pad), n, M, lambda pad: [first(pad), [wf("gate_w")]])
        g = gate() if launch > SHARED_STREAM_ROWS else None
        pq = self.padded(self.quant[H], lambda pad: site("per_token_group_fp8_quant_packed", rows), n, M, lambda pad: [first(pad)])
        sgu = self.wide(self.mm(H, 2 * SI), site("fp8_gemm_nt_op", rows), [Read(pq(z), 0, H)], [Read(pq(z), H, H // 128)],
                        [wf("sh_gate_up_w")], [wf("sh_gate_up_ws")], count=M)
        si = self.wide(self.silu[SI], site("silu_and_mul", rows), [Read(sgu(z), 0, 2 * SI)], count=M)
        sq = self.wide(self.quant[SI], site("per_token_group_fp8_quant_packed", rows), [Read(si(z), 0, SI)], count=M)
        sd = self.wide(self.mm(SI, H), site("fp8_gemm_nt_op", rows), [Read(sq(z), 0, SI)], [Read(sq(z), SI, SI // 128)],
                       [wf("sh_down_w")], [wf("sh_down_ws")], count=M)
        g = g or gate()
        rq = self.padded(self.routed_quant, lambda pad: site("routed_input_quant", rows), n, M, lambda pad: [first(pad)])
        experts = [wf("w13_ws"), wf("w2_ws")]
        w13, w2 = self.grid(wf("w13")[1], 2 * SI, H), self.grid(wf("w2")[1], H, SI)
        mo = self.padded(self.moe, lambda pad: site("routed", rows, not pad), n, M,
                         lambda pad: [[Read(g(z), 0, E)], [wf("gate_bias")], [Read(rq(z), 0, H)], [Read(rq(z), H, H // 128)], [w13],
                                      [experts[0]], [w2], [experts[1]]])
        return self.wide(self.res_add, site("residual", rows), [Read(sd(z), 0, H)], [Read(mo(z), 0, H)], count=M)

    # the draft layer
    def draft_site(self, op: str, rows: str, real: bool = True) -> str:
        return f"{self.tee(op, rows, real)}{f'layers.{self.s.NL}/' if op in DRAFT_LAYERED else ''}{op}"

    def first_draft(self, fin: Place) -> dict[str, Any]:
        """The draft layer's first pass over the target's rows at its launch, with its own indexer, and the one token a
        request it drafts from the row its later passes continue from."""
        e, H, z = self.e, self.s.H, self.row0()
        e.section()
        start = None
        for r in range(self.q):
            at = e.call(self.shard, "t=N/embed_tokens", [H_], [self.w("embed")], count=self.rows(r))
            start = start or at
        assert start is not None
        ar = self.reduce(per_row(start), H, lambda r: "t=N/all_reduce", self.rows, lambda r: self.flag(r, "one"))
        c = self.looped(self.runs, lambda row: [e.call(self.pos(self.keys(row) - 1), "t=N/eh_norm/pos")])[0]
        eh = self.wide(self.eh_norm, self.eh_site, [Read(c(z), 0, 1)], [Read(ar(z), 0, H)], [Read(fin(z), 0, H)],
                       [self.w("draft.enorm")], [self.w("draft.hnorm")], count=self.R)
        return self.draft_layer(eh, None)

    def draft_layer(self, eh: Place, prev: dict[str, Any] | None, p: int = 1) -> dict[str, Any]:
        """Draft pass ``p``'s decoder layer and head after its eh-norms ``eh``: the first pass (``prev`` None) over the
        target's rows at its launch, selecting each row's keys; a later one over a row a request at the later launch, reading
        the first pass's selection and rows (``prev``)."""
        s, e, H, z = self.s, self.e, self.s.H, self.row0()
        later = prev is not None
        M, n, launch = (self.Mq, Lin(None, self.q), self.shape.later) if later else (self.M, self.R, self.shape.launch)
        rows = "Mq" if later else "M"

        def site(op: str, kind: str = rows, real: bool = True) -> str:
            if kind == "n" and later:
                kind = "q"
            return self.draft_site(op, kind, real)

        def wf(name: str) -> tuple:
            return self.w(f"draft.layer.{name}")

        def iwf(name: str) -> tuple:
            return self.w(f"draft.indexer.{name}")
        ep = self.padded(self.cublas(launch, 2 * H, H), lambda pad: site("eh_proj"), n, M,
                         lambda pad: [[H_] if pad else [Read(eh(z), 0, 2 * H)], [self.w("draft.eh_proj")]])
        x = self.wide(self.rms(launch), site("input_layernorm"), [Read(ep(z), 0, H)], [wf("ln1")], count=M)
        if later:
            o = self.later_attention(x, site, wf, prev, p)
            got: dict[str, Any] = {}
        else:
            got = self.attention(x, M, site, wf, iwf, None, draft=True)
            o = got["o"]
        post = self.reduce_norm(o, (ep, 0, True), wf("ln2"), site, "post_attention_layernorm", later)
        out = self.moe_ffn(post, n, M, launch, site, wf)
        fin = self.reduce_norm(out, (post, H, True), self.w("draft.shared_head_norm"), site, "norm", later)
        lm = []
        for r in range(self.q):
            row = Lin(None, r) if later else self.first[r] + self.cont(r)
            lm.append(e.call(self.cublas(self.q, H, s.VS), "t=N/lm_head" if later else f"{self.tee('lm_head', 'q')}lm_head",
                             [Read(fin(z) + row, 0, H)], [self.w("lm_head")]))
        ag = [e.call(self.gather, "t=N/all_gather", [self.ring(lm[r], s.VS, True)]) if s.world > 1 else lm[r] for r in range(self.q)]
        pick = "t=N/argmax" if later else f"{self.tee('argmax', 'q')}argmax"
        sel = [e.call(self.select, pick, [Read(ag[r], 0, s.V)]) for r in range(self.q)]
        if later:
            assert prev is not None
            return {"fin": fin, "sel": sel, "settings": prev["settings"], "lat": prev["lat"], "first": False}
        return {"fin": fin, "sel": sel, "settings": got["sel"], "lat": got["lat"], "first": True}

    def later_draft(self, p: int, prev: dict[str, Any]) -> dict[str, Any]:
        """Draft pass p (2 to k) over one row a request at the later launch, continuing from the row its later passes continue
        from and reading the selection the first pass made for that row."""
        e, H, z = self.e, self.s.H, self.row0()
        e.section()
        emb = self.wide(self.shard, "t=N/embed_tokens", [Read(prev["sel"][0], 0, 1)], [self.w("embed")], count=self.q)
        ar = self.reduce(emb, H, lambda r: "t=N/all_reduce", lambda r: 1, lambda r: True, lambda r: Lin(None, r))
        c = [e.call(self.pos(self.start(r) + self.cont(r) + p - 1), "t=N/eh_norm/pos") for r in range(self.q)]
        eh = []
        for r in range(self.q):
            hidden = Read(prev["fin"](z) + self.first[r] + self.cont(r), 0, H) if prev["first"] else Read(prev["fin"](z) + r, 0, H)
            eh.append(e.call(self.eh_norm, self.eh_site, [Read(c[r], 0, 1)], [Read(ar(z) + r, 0, H)], [hidden],
                             [self.w("draft.enorm")], [self.w("draft.hnorm")]))
        return self.draft_layer(per_row(eh[0]), prev, p)

    def later_attention(self, x: Place, site: Callable[..., str], wf: Callable[[str], Any], prev: dict[str, Any], p: int) -> Place:
        """A later draft pass's attention over its one row a request at the later launch, each reading the first pass's
        selection and latent rows for the row its request continues from."""
        s, e, q, Mq, z = self.s, self.e, self.q, self.Mq, self.row0()
        H, QL, KVL, RD, NOPE, NH = s.H, s.mla.QL, s.mla.KVL, s.mla.R, s.mla.NOPE, s.mla.NH
        W = KVL + RD
        q8 = self.wide(self.quant[H], site("fp8_quant"), [Read(x(z), 0, H)], count=Mq)
        qkv = self.wide(self.mm(H, QL + W), site("fused_qkv_a_proj"), [Read(q8(z), 0, H)], [Read(q8(z), H, H // 128)], [wf("qkv_a_w")],
                        [wf("qkv_a_ws")], count=Mq)
        qa = self.wide(self.dsa_rms, site("q_a_layernorm", "q"), [Read(qkv(z), 0, QL)], [wf("q_a_ln")], count=q)
        pos = [self.start(r) + self.cont(r) + p - 1 for r in range(q)]
        for r in range(q):
            e.call(self.latent, site("kv_a_layernorm", "q"), [Read(qkv(z) + r, QL, W)], [wf("kv_a_ln")], [self.rope(pos[r])], [wf("k_scale")])
        qq = self.padded(self.quant[QL], lambda pad: site("fp8_quant"), q, Mq, lambda pad: [[H_] if pad else [Read(qa(z), 0, QL)]])
        qb = self.wide(self.mm(QL, NH * (NOPE + RD)), site("q_b_proj"), [Read(qq(z), 0, QL)], [Read(qq(z), QL, QL // 128)], [wf("q_b_w")],
                       [wf("q_b_ws")], count=Mq)
        uk = self.wide(self.uk, site("W_UK_T"), [Read(qb(z), 0, NH * NOPE, (NOPE, NOPE + RD, 1))], self.heads_of(wf, "w_uk_t", NOPE, KVL),
                       count=Mq)
        mq = [e.call(self.mqa_q, site("mqa_q", "q"), [Read(uk(z) + r, 0, NH * KVL)], [Read(qb(z) + r, NOPE, NH * RD, (RD, NOPE + RD, 1))],
                     [self.rope(pos[r])]) for r in range(q)]
        NS = Lin.of("p3")
        pad: list[At] = []
        sp = []
        for r in range(q):
            T = self.start(r) + self.cont(r) + 1
            hist = [H_] if self.flag(r, "hist") else []
            mine = Rows(prev["lat"](self.row(r, Lin())), self.cont(r) + 1, W, W)
            if self.flag(r, "cont_long"):
                if not pad:
                    pad.append(e.call(self.pad8, "t=N/sparse_mla_rows[t=N]/pad"))
                rp = self.concentrate(T, prev["settings"](self.row(r, self.cont(r))), [*hist, mine], pad[0],
                                      lambda: site("sparse_mla_rows[t=N]", "q"))
                read: list[Any] = [Read(rp, 0, TOPK * W)]
                Tn: Lin | int = TOPK
            else:
                read, Tn = [*hist, mine], T
            sp.append(e.call(self.sparse(Tn, NS), site(f"sparse_mla[t=N,ctas=$({NS.text()})]", "q"),
                             [Read(mq[r], 0, NH * KVL, (KVL, W, 1))], [Read(mq[r], KVL, NH * RD, (RD, W, 1))], read))
        return self.later_out(sp, site, wf)

    def later_out(self, sp: list[At], site: Callable[..., str], wf: Callable[[str], Any]) -> Place:
        s, e, q, Mq = self.s, self.e, self.q, self.Mq
        HV = s.mla.NH * s.mla.VH
        uv = [e.call(self.uv, site("W_UV", "q"), [Read(sp[r], 0, s.mla.NH * s.mla.KVL)], self.heads_of(wf, "w_uv", s.mla.KVL, s.mla.VH)) for r in range(q)]
        oq = self.padded(self.quant[HV], lambda pad: site("fp8_quant"), q, Mq, lambda pad: [[H_] if pad else [Read(uv[0], 0, HV)]])
        z = self.row0()
        return self.wide(self.mm(HV, s.H), site("o_proj"), [Read(oq(z), 0, HV)], [Read(oq(z), HV, HV // 128)], [wf("o_w")], [wf("o_ws")],
                         count=Mq)
