"""FlashInfer's trtllm all-reduces as word Definitions, GLM-5.3's TP8 ones on 8 cc 10.3 GPUs of 148 SMs (B300) without NVSwitch
multicast (vLLM d9105ea80, FlashInfer 0.6.18), and the Definition and statics of a covered call on any route (`route_binding`,
`fused_binding`).

    AllReduceTrtllmCoordinate_v1{WORLD,SHOT,FP32ACC}
                                              (col: Array<WORLD, bf16>) -> bf16
    AllReduceTrtllm_v1{WORLD,N,SHOT,FP32ACC}  (parts: Array<WORLD, Array<N, bf16>>) -> Array<N, bf16>
    AllReduceRmsNormTrtllm_v1{WORLD,N,SHOT,CLUSTER,EPS,FMA}
                                              (parts, res: Array<N, bf16>, w: Array<N, bf16>) -> (normed, residual')

On such a node FlashInfer's workspace is trtllm's and symmetric memory is off; the sizes vLLM's dispatch reads there are the node
record's ``dispatch`` (`tp_allreduce_nodes.node_dispatch`): FlashInfer's all-reduce to its ``max_workspace_size`` (5461 tokens at N 6144), the custom
all-reduce's 8 MiB inside it so never, then NCCL (`tp_allreduce_ring`); the fused call to 4 MiB (341 tokens).  The trtllm
all-reduce (`allreduce_fusion_kernel` pattern ``kAllReduce``) sums rank 0 then ranks 1..7 in FADD.FTZ, rounded to bf16 after each
add unless ``fp32_acc`` (the fused call's); its one-shot (`trtllm_shot`) writes -0 as +0 first.  The fused call adds the residual
in f32 and rounds once, and its norm is MNNVL's one-shot norm with every square an FFMA, at the cluster `trtllm_grid` picks from
the kernel's registers, which the capture decides by their regime.  The node's routes are its record's, keyed on its device alone,
each at the Definition and statics it states, which `check_stated` holds to these dispatch sizes and NCCL's probes.
"""
from __future__ import annotations

from verity.circuits.defs import bind, composite
from verity.circuits.ops.prims import ZERO32
from verity.circuits.refs import tuple_of
from verity.circuits.types import Array, Tuple

from verity_vllm.definitions.registry import prims as P
from verity_vllm.definitions.registry import tp_allreduce as TA
from verity_vllm.definitions.registry import tp_allreduce_ring as TR
from verity_vllm.definitions.registry.prims import BF16
from verity_vllm.definitions.registry.tp_allreduce_nodes import multimem_tree

__all__ = ["AllReduceRmsNormTrtllm", "AllReduceTrtllm", "AllReduceTrtllmCoordinate", "TRTLLM_FUSED_ONE_SHOT_BYTES",
           "TRTLLM_ONE_SHOT_COMM_BYTES", "check_stated", "fused_binding", "route_binding", "trtllm_grid", "trtllm_shot"]

#: vLLM `_FI_ALLREDUCE_ONE_SHOT_MAX_SIZES_MB` at cc 10.3 and 8 ranks: the fused trtllm call is one-shot up to M * N * 2 B
TRTLLM_FUSED_ONE_SHOT_BYTES = 2 * 1024 * 1024
#: FlashInfer `_use_oneshot_heuristics` at 8 ranks: the standalone trtllm all-reduce is one-shot up to M * N * 2 B * WORLD * 2
TRTLLM_ONE_SHOT_COMM_BYTES = 42 * 1024 * 1024


def trtllm_shot(M: int, N: int, world: int, *, fused: bool) -> int:
    """FlashInfer's trtllm strategy for M tokens of N bf16 over `world` (8) ranks at cc 10.3: 1 (one-shot) or 2. The fused call
    takes vLLM's `_FI_ALLREDUCE_ONE_SHOT_MAX_SIZES_MB` (2 MiB of M * N * 2 B); the standalone one FlashInfer's
    `_should_use_oneshot` (M * N * 2 B * WORLD under 42 MiB at 8 ranks)."""
    if world != 8:
        raise ValueError(f"world={world}: the trtllm one-shot sizes are stated here at 8 ranks")
    if fused:
        return 1 if M * N * 2 <= TRTLLM_FUSED_ONE_SHOT_BYTES else 2
    return 1 if M * N * 2 * world * 2 <= TRTLLM_ONE_SHOT_COMM_BYTES else 2


def trtllm_grid(M: int, N: int, shot: int, sm_count: int, max_threads: int, world: int = 8) -> tuple[int, int]:
    """(BLOCK, CLUSTER) of FlashInfer's trtllm `allreduce_fusion_kernel_launcher` for M tokens of N bf16 on `sm_count` SMs, its
    kernel's most threads per CTA `max_threads` (``min(65536 / registers, 1024)``): 8-element threads over a cluster of up to 8
    CTAs, then halved while its M (one-shot) or ceil(M / WORLD) (two-shot) clusters fill more than every SM."""
    ceil = lambda a, b: -(-a // b)  # noqa: E731
    threads = N // 8
    cluster = 8
    while threads % cluster and cluster > 1:
        cluster //= 2
    block = threads // cluster
    while block < 128 and cluster >= 2:
        block, cluster = block * 2, cluster // 2
    clusters = M if TA.strategy(shot) == 1 else ceil(M, world)
    while clusters * cluster > sm_count and cluster > 1 and block <= max_threads // 2:
        block, cluster = block * 2, cluster // 2
    return block, cluster


def check_stated(rec: dict) -> dict:
    """`rec`, a node record without multicast, when each route's statics are what they state at its every token count: a trtllm
    route's SHOT the one `trtllm_shot` picks, a ring's layout the one its record's NCCL probes decoded at each probed M inside it
    (`tp_allreduce_ring.nccl_ring_layout`), one at least; else ValueError."""
    world = rec["world"]
    for i, r in enumerate(rec["routes"]):
        where, st = f"node record: routes[{i}]", r["statics"]
        if r["route"] == "pynccl_comm":
            if rec["nccl"] is None or rec["nccl"]["fit"] != "bf16":
                raise ValueError(f"{where}: NCCL's ring needs nccl.fit bf16 (a bf16 add at every hop)")
            probed = [s for s in rec["nccl"]["sizes"] if s["N"] == r["N"] and r["lo"] <= s["M"] <= r["hi"]]
            want = lambda s: TR.nccl_ring_layout(st["RING"], world, s["M"] * s["N"], int(st["CHANNELS"]))  # noqa: E731
            got = lambda s: [(lo, hi, multimem_tree(s["trees"][t], world)) for lo, hi, t in s["runs"]]  # noqa: E731
            if not probed or any(got(s) != want(s) for s in probed):
                raise ValueError(f"{where}: NCCL's probes inside {r['lo']}..{r['hi']} tokens do not decode as RING {st['RING']} on "
                                 f"{st['CHANNELS']} channels")
        elif {trtllm_shot(M, r["N"], world, fused=r["route"] == "fused") for M in (r["lo"], r["hi"])} != {st["SHOT"]}:
            raise ValueError(f"{where}: SHOT {st['SHOT']} is not trtllm's at {r['lo']}..{r['hi']} tokens of {r['N']}")
    return rec


def route_binding(c: TA.Captured, world: int, M: int, N: int, rows: int | None = None) -> tuple[object, dict]:
    """The Definition and statics of one covered communicator all-reduce of [M,N] over `world` ranks: one call over the `rows` * N
    words of this request's rows among the launch's M tokens (default all M).  The launch's M picks the kernel; a call of fewer
    rows than the launch is only stated for a `tp_allreduce.offset_free` route, since the others reduce an element by its offset
    in the launch."""
    rows = M if rows is None else int(rows)
    if rows != M and not TA.offset_free(c, world):
        raise ValueError(f"route {c.route!r} ({c.definition} {c.statics}) reduces an element by its offset among the launch's {M} "
                         f"tokens, which a call of this request's {rows} rows does not know")
    size = rows * N
    binding = {
        "AllReduceMnnvl_v1": lambda: (TA.AllReduceMnnvl, {"WORLD": world, "N": size, "SHOT": TA.mnnvl_shot(M, N, world)}),
        "AllReduceTrtllm_v1": lambda: (AllReduceTrtllm, {"WORLD": world, "N": size, "SHOT": int(c.statics["SHOT"]), "FP32ACC": False}),
        "AllReduceNcclRing_v1": lambda: (TR.AllReduceNcclRing, {"WORLD": world, "SIZE": size, **c.statics}),
        "AllReduceMultimem_v1": lambda: (TA.AllReduceMultimem, {"WORLD": world, "SIZE": size, **c.statics}),
        "AllReduceCustom_v1": lambda: (TA.AllReduceCustom, {"WORLD": world, "SIZE": size, **c.statics}),
        "AllReduceNcclTree_v1": lambda: (TA.AllReduceNcclTree,
                                         {"WORLD": world, "SIZE": size, "CHAIN": TA.nccl_chain(c.statics["CHAIN"], world)}),
    }.get(c.definition)
    if binding is None:
        raise ValueError(f"covered route {c.route!r} names unsupported definition {c.definition!r}")
    return binding()


def fused_binding(c: TA.Captured, world: int, M: int, N: int, eps: float, sm_count: int) -> tuple[object, dict]:
    """The Definition and statics of one token of a covered fused call (`fused_allreduce_rms_norm`) of a launch of M tokens of N over
    `world` ranks on `sm_count` SMs: MNNVL's shot and grid (`tp_allreduce.mnnvl_shot`, `mnnvl_grid`), or the shot and cluster
    trtllm's route states, at the route's FMA."""
    if c.route != "fused":
        raise ValueError(f"route {c.route!r} is not the fused call")
    if c.definition == "AllReduceRmsNormMnnvl_v1":
        return TA.AllReduceRmsNormMnnvl, {"WORLD": world, "N": N, "SHOT": TA.mnnvl_shot(M, N, world),
                                          "CLUSTER": TA.mnnvl_grid(M, N, sm_count)[1], "EPS": eps, "FMA": bool(c.statics["FMA"])}
    if c.definition == "AllReduceRmsNormTrtllm_v1":
        return AllReduceRmsNormTrtllm, {"WORLD": world, "N": N, "SHOT": int(c.statics["SHOT"]),
                                        "CLUSTER": int(c.statics["CLUSTER"]), "EPS": eps, "FMA": bool(c.statics["FMA"])}
    raise ValueError(f"covered fused route names unsupported definition {c.definition!r}")


def _trtllm_sum(B, S, col, zero, neg0):
    shot, W = TA.strategy(S.SHOT), TA.ranks(S.WORLD)
    xs = [B.call(P.Bf16ToF32, col[r]) for r in range(W)]
    if shot == 1:
        xs = [B.call(P.SelectF32, B.call(P.I32Eq, x, neg0), zero, x) for x in xs]
    acc = xs[0]
    for i, x in enumerate(xs[1:]):
        acc = B.call(P.F32AddFtzV2, acc, x)
        if not S.FP32ACC and i < W - 2:
            acc = B.call(P.Bf16ToF32, B.call(P.F2fpBf16, acc))
    return B.call(P.F2fpBf16, acc)


@composite("AllReduceTrtllmCoordinate", 1, ["WORLD", "SHOT", "FP32ACC"],
           lambda S: ((("col", Array(int(S.WORLD), BF16)),), BF16),
           conformance="not-yet-established: exercised through the exact-model-tested AllReduceTrtllm_v1 and "
                       "AllReduceRmsNormTrtllm_v1 captures on 8 cc 10.3 GPUs, not tested separately "
                       "(`CAPTURED`, tests/properties/glm53_tp8_allreduce_capture_gpu.py)")
def AllReduceTrtllmCoordinate(B, S, col):
    """One element of FlashInfer's trtllm all-reduce (`allreduce_sum`): rank 0's word, then ranks 1..WORLD-1 added in FTZ f32
    (``vec_add``, FADD.FTZ), each sum rounded to bf16 unless FP32ACC, then F2FP; SHOT 1 (the Lamport one-shot) writes each rank's
    -0 as +0 first (``remove_neg_zero``), SHOT 2 (``twoshot_sync``) does not."""
    return _trtllm_sum(B, S, col, B.call(ZERO32), B.call(TA._NEG_ZERO32))


@composite("AllReduceTrtllm", 1, ["WORLD", "N", "SHOT", "FP32ACC"],
           lambda S: ((("parts", Array(int(S.WORLD), Array(S.N, BF16))),), Array(S.N, BF16)),
           conformance="exact-model-tested: GLM-5.3 TP8 on 8 cc 10.3 GPUs (148 SMs) without multicast at vLLM's defaults, 1-5461 "
                       "tokens at N=6144, both shots (`CAPTURED`, tests/properties/glm53_tp8_allreduce_capture_gpu.py)")
def AllReduceTrtllm(B, S, parts):
    """FlashInfer's trtllm all-reduce of WORLD ranks' N-vectors (`allreduce_fusion`, pattern `kAllReduce`): one
    `AllReduceTrtllmCoordinate_v1` per element."""
    return B.batch(bind(AllReduceTrtllmCoordinate, WORLD=S.WORLD, SHOT=TA.strategy(S.SHOT), FP32ACC=bool(S.FP32ACC)), parts,
                   axes=(1,))


@composite("AllReduceRmsNormTrtllm", 1, ["WORLD", "N", "SHOT", "CLUSTER", "EPS", "FMA"],
           lambda S: ((("parts", Array(int(S.WORLD), Array(S.N, BF16))), ("res", Array(S.N, BF16)), ("w", Array(S.N, BF16))),
                      Tuple(Array(S.N, BF16), Array(S.N, BF16))),
           conformance="exact-model-tested: GLM-5.3 TP8 on 8 cc 10.3 GPUs (148 SMs) without multicast at vLLM's defaults, 1-341 "
                       "tokens at N=6144, both shots and every launch geometry "
                       "(`CAPTURED`, tests/properties/glm53_tp8_allreduce_capture_gpu.py)")
def AllReduceRmsNormTrtllm(B, S, parts, res, w):
    """FlashInfer's trtllm all-reduce + residual add + RMSNorm (`kARResidualRMSNorm`, ``fp32_acc``, weight bias 0) of one token:
    `AllReduceTrtllm_v1` with FP32ACC, r = bf16(f32(a) + f32(res)) (FADD.FTZ), each thread's sum of squares from +0 by FFMA in
    `blockReduceSumV2`'s geometry over CLUSTER CTAs, ``rs = rsqrt(sum * rcp(N) + EPS)`` (FMA: one FFMA) and
    ``bf16((f32(r) * rs) * (0 + f32(w)))``. Returns (normed, r)."""
    N, shot = int(S.N), TA.strategy(S.SHOT)
    TA._fused_geometry(N, int(S.CLUSTER))
    zero = B.call(ZERO32)
    a = B.call(bind(AllReduceTrtllm, WORLD=S.WORLD, N=N, SHOT=shot, FP32ACC=True), parts)
    r = B.batch(P.F2fpBf16, B.batch(P.F32AddFtzV2, B.batch(P.Bf16ToF32, a, axes=(0,)), B.batch(P.Bf16ToF32, res, axes=(0,)),
                                    axes=(0, 0)), axes=(0,))
    rf = B.batch(P.Bf16ToF32, r, axes=(0,))
    return tuple_of(TA._mnnvl_apply(B, 1, zero, rf, w, TA._mnnvl_scale(B, S, zero, r, rf, fma_square=True)), r)
