"""`registry.tp_allreduce` and `registry.boolean_tp_allreduce`, GLM-5.3's TP8 all-reduces on 8x H200 and NCCL's tree all-reduce at
TP4 on the RTX PRO 6000: the word Definitions agree with `tp_allreduce_check`'s numpy models of the kernels (FlashInfer's MNNVL
all-reduce and its fused residual add + RMSNorm, vLLM's custom all-reduce, NCCL's chain of ``__hadd2``), which are written from the
kernels, on random, special and cancelling words; the dispatch helpers name the kernels vLLM d9105ea80 and FlashInfer 0.6.18 launch
at GLM-5.3's H and the route batch invariance pins at TP4, keyed on the device and NCCL's transport; the Boolean versions agree with
their word Definitions, are pinned by gate count and program digest, and pass `Q_word_v1{X=16, W=32}`'s cut check."""
from __future__ import annotations

import itertools
import json

import numpy as np
import pytest
from verity.circuits import boolean as BL
from verity.circuits import codec
from verity.circuits import evaluation as E
from verity.circuits import partition_object as PO
from verity.circuits.boolean import trace as TR
from verity.circuits.defs import REGISTRY, bind
from verity.circuits.evaluation import bits as BS
from verity.circuits.evaluation.reference import standalone_call
from verity.circuits.ops.boolean import versions as SW

from verity_vllm.definitions.registry import boolean_tp_allreduce as BA
from verity_vllm.definitions.registry import tp_allreduce as TA
from verity_vllm.definitions.registry import tp_allreduce_check as K
from verity_vllm.definitions.registry import tp_allreduce_trtllm as TT

H = 6144
#: signed zeros, the smallest and largest subnormals, the smallest normals, +-1, the finite maxima, infinities, NaNs
SPECIALS = np.array([0x0000, 0x8000, 0x0001, 0x8001, 0x007F, 0x807F, 0x0080, 0x8080, 0x3F80, 0xBF80, 0x7F7F, 0xFF7F, 0x7F80,
                     0xFF80, 0x7FC0, 0x7F81, 0xFFFF], np.uint16)


def _bf16(rng, shape, scale: float = 1.0) -> np.ndarray:
    return ((rng.standard_normal(shape) * scale).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)


def _rows(rng, n: int, world: int) -> np.ndarray:
    """(n, world) partials: random words, special words, and near-cancelling values of alternating sign."""
    base = rng.integers(0, 0x7F00, (n, 1), dtype=np.int64)
    canc = (base + rng.integers(-2, 3, (n, world))).clip(0, 0x7F7F) | (np.arange(world) % 2) << 15
    return np.concatenate([rng.integers(0, 1 << 16, (n, world), dtype=np.int64), SPECIALS[rng.integers(0, len(SPECIALS), (n, world))],
                           canc]).astype(np.uint16)


def _out(out, n: int) -> np.ndarray:
    parts = out if isinstance(out, (tuple, list)) else [out]
    return np.concatenate([np.asarray(a, np.uint64).reshape(n, -1) for a in parts], axis=1)


# --- dispatch ------------------------------------------------------------------------------------------------------------------

def test_the_kernels_vllm_launches_at_glm53() -> None:
    """At H 6144, TP 8: the fused path up to 42 tokens, one-shot up to 10; the fused kernels' cluster geometry on 132 SMs; the
    custom all-reduce 1-stage below 256 KiB."""
    assert TA.fused_max_tokens(H, 8) == 42
    assert [TA.mnnvl_shot(m, H, 8) for m in (1, 10, 11, 42)] == [1, 1, 2, 2]
    grid = {m: TA.mnnvl_grid(m, H, TA.UNSTATED_NODE[0][1]) for m in range(1, 70)}
    assert {m for m, g in grid.items() if g == (96, 8)} == set(range(1, 17))
    assert {m for m, g in grid.items() if g == (192, 4)} == set(range(17, 34))
    assert {m for m, g in grid.items() if g == (384, 2)} == set(range(34, 67))
    assert grid[67] == (768, 1)
    assert TA.custom_stage(8, 256 * 1024 - 2) == 1 and TA.custom_stage(8, 256 * 1024) == 2 and TA.custom_stage(2, 1 << 23) == 1


@pytest.mark.parametrize("size", [8, 40, 64, 72, 8 * 1000 + 24])
def test_custom_owners_are_the_2stage_kernels_parts(size: int) -> None:
    """Every element has one owner: pack p's is min(p // part, WORLD-1), part = packs // WORLD, rank WORLD-1 when part is 0."""
    W = 8
    runs = TA.custom_owners(W, size, 2)
    assert runs[0][0] == 0 and runs[-1][1] == size and all(a[1] == b[0] for a, b in zip(runs, runs[1:]))
    part = size // 8 // W
    owner = np.concatenate([np.full(hi - lo, o) for lo, hi, o in runs])
    want = np.array([min(e // 8 // part, W - 1) if part else W - 1 for e in range(size)])
    assert (owner == want).all()
    assert TA.custom_owners(W, size, 1) == [(0, size, 0)]


def test_statics_are_checked() -> None:
    for eps in (0.0, -1e-5, 1e-40, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="positive normal"):
            TA.eps_bits(eps)
    for N, cluster in ((520, 2), (768, 2), (512, 3), (256 * 8 * 8 * 2, 1)):
        with pytest.raises(ValueError):
            TA._fused_geometry(N, cluster)
    with pytest.raises(ValueError, match="two ranks"):
        E.evaluate(bind(TA.AllReduceMnnvlCoordinate, WORLD=1, SHOT=1), [0])
    with pytest.raises(ValueError, match="one-shot"):
        E.evaluate(bind(TA.AllReduceMnnvlCoordinate, WORLD=2, SHOT=3), [0, 0])


# --- the word Definitions against the numpy models --------------------------------------------------------------------------

@pytest.mark.parametrize("world,shot", list(itertools.product((2, 8), (1, 2))))
def test_mnnvl_coordinate_is_the_kernels_sum(world: int, shot: int) -> None:
    x = _rows(np.random.default_rng(world * 10 + shot), 1500, world)
    got = _out(E.evaluate_batch(bind(TA.AllReduceMnnvlCoordinate, WORLD=world, SHOT=shot), x), len(x)).reshape(-1)
    assert (got == K.mnnvl_rows(x.T, shot)).all()


def test_mnnvl_negative_zero() -> None:
    """A sum that cancels to a negative subnormal flushes to -0: one-shot writes it, two-shot's +0 + sum makes it +0; a later
    rank's -0 payload is read as +0 (the Lamport sanitize), so the one-shot sum after it is +0."""
    a, b = int(np.float32(-1.5 * 2.0**-126).view(np.uint32)) >> 16, int(np.float32(2.0**-126).view(np.uint32)) >> 16
    for col, want in (([0] * 6 + [a, b], (0x8000, 0x0000)), ([0] * 5 + [a, b, 0x8000], (0x0000, 0x0000))):
        got = tuple(E.evaluate(bind(TA.AllReduceMnnvlCoordinate, WORLD=8, SHOT=s), col)[0] for s in (1, 2))
        assert got == want == tuple(int(K.mnnvl_rows(np.array(col, np.uint16)[:, None], s)[0]) for s in (1, 2))


@pytest.mark.parametrize("stage,size", [(1, 64), (2, 64), (2, 40), (2, 72)])
def test_custom_rows_are_the_kernels_sums(stage: int, size: int) -> None:
    rng = np.random.default_rng(stage * 100 + size)
    parts = np.concatenate([rng.integers(0, 1 << 16, (40, 8, size)), SPECIALS[rng.integers(0, len(SPECIALS), (10, 8, size))]])
    parts = parts.astype(np.uint16)
    got = _out(E.evaluate_batch(bind(TA.AllReduceCustom, WORLD=8, SIZE=size, STAGE=stage), parts), len(parts))
    want = np.stack([K.custom_rows(p, stage) for p in parts])
    assert (got == want).all()


def _fused_cases(rng, M: int, N: int):
    """M tokens of hidden-state-like partials, residuals and weights, then one token with special words in every operand."""
    parts, res, w = _bf16(rng, (8, M, N), 0.5), _bf16(rng, (M, N), 2.0), _bf16(rng, (N,), 0.1)
    sp = lambda shape: SPECIALS[rng.integers(0, len(SPECIALS) - 3, shape)]  # noqa: E731  (no NaN: a NaN makes every word 0x7FFF)
    parts = np.concatenate([parts, sp((8, 1, N))], axis=1)
    res = np.concatenate([res, sp((1, N))])
    return parts, res, w


@pytest.mark.parametrize("shot,N,cluster,fma", [(1, 256, 1, False), (2, 256, 1, True), (1, 512, 2, True), (2, 512, 2, False),
                                                (1, 1536, 2, False), (2, 1536, 2, True)])
def test_fused_norm_is_the_kernels(shot: int, N: int, cluster: int, fma: bool) -> None:
    """One token per evaluation; N = 1536 over 2 CTAs is 3 warps per CTA, so the block's second butterfly reads +0 lanes."""
    rng = np.random.default_rng(N + shot + cluster)
    parts, res, w = _fused_cases(rng, 2, N)
    want_out, want_r = K.mnnvl_norm_rows(parts, res, w, shot, cluster, 1e-5, fma)
    d = bind(TA.AllReduceRmsNormMnnvl, WORLD=8, N=N, SHOT=shot, CLUSTER=cluster, EPS=1e-5, FMA=fma)
    for m in range(res.shape[0]):
        got = np.array(E.evaluate(d, parts[:, m].reshape(-1).tolist(), res[m].tolist(), w.tolist()), np.uint16)
        assert (got[:N] == want_out[m]).all() and (got[N:] == want_r[m]).all(), m


def test_a_nan_partial_makes_every_normed_word_0x7fff() -> None:
    rng = np.random.default_rng(7)
    parts, res, w = _bf16(rng, (8, 1, 256)), _bf16(rng, (1, 256)), _bf16(rng, (256,))
    parts[3, 0, 17] = 0x7FC0
    for shot in (1, 2):
        out, r = K.mnnvl_norm_rows(parts, res, w, shot, 1, 1e-5, False)
        got = np.array(E.evaluate(bind(TA.AllReduceRmsNormMnnvl, WORLD=8, N=256, SHOT=shot, CLUSTER=1, EPS=1e-5, FMA=False),
                                  parts[:, 0].reshape(-1).tolist(), res[0].tolist(), w.tolist()), np.uint16)
        assert (got[:256] == 0x7FFF).all() and (got[:256] == out[0]).all() and (got[256:] == r[0]).all()


def test_the_fma_static_is_not_vacuous() -> None:
    """Fused or not, ``sum * rcp(N) + EPS`` differs on a few tokens' normed words at GLM-5.3's N (rcp(6144) is inexact; at a
    power of two the product is exact and FMA changes nothing): about 1 in 200 tokens of small activations, which is how the
    capture decides FMA. About 5 s."""
    rng = np.random.default_rng(12)
    differ = 0
    for _ in range(10):
        parts, res, w = _bf16(rng, (8, 200, H), 0.01 / 3), _bf16(rng, (200, H), 0.01), _bf16(rng, (H,))
        a, b = (K.mnnvl_norm_rows(parts, res, w, 1, 8, 1e-5, fma)[0] for fma in (False, True))
        differ += int((a != b).any(axis=1).sum())
    assert differ == 9


# --- NCCL's tree at TP4 -------------------------------------------------------------------------------------------------------

TP4 = (0, 1, 2, 3)
#: the switches of the TP4 capture's ranks: vLLM's batch invariance and NCCL's SHM transport
BI_ENV = {"VLLM_BATCH_INVARIANT": "1", "NCCL_P2P_DISABLE": "1"}


def test_batch_invariance_routes_every_call_to_pynccl_and_the_tp4_entry_is_keyed_on_device_and_transport() -> None:
    s = TA.settings_of(True, BI_ENV)
    assert s == {"custom_all_reduce": False, "symmetric_memory": True, "flashinfer": True, "batch_invariant": True, "nccl_transport": "shm"}
    assert TA.settings_of(True, {**BI_ENV, "NCCL_SHM_DISABLE": "1"})["nccl_transport"] is None
    assert TA.settings_of(False, {"VLLM_BATCH_INVARIANT": "0", "NCCL_P2P_DISABLE": "x"}) == {
        "custom_all_reduce": True, "symmetric_memory": True, "flashinfer": True, "batch_invariant": False, "nccl_transport": None}
    assert {TA.served_route(s, M, 8192) for M in (1, 256, 4096)} == {(TA.BATCH_INVARIANT, "pynccl_comm")}
    assert TA.served_route(TA.settings_of(True, {}), 1, H) == ("custom-off", "fi_ar_comm")
    assert TA.device_of((12, 0), 188) == TA.device_of("12.0", 188) == TA.RTX_PRO_6000
    on = dict(world=4, device=TA.RTX_PRO_6000, transport="shm")
    c = TA.covered(TA.BATCH_INVARIANT, 8192, "pynccl_comm", 1, **on)
    assert c is not None and c is TA.covered(TA.BATCH_INVARIANT, 8192, "pynccl_comm", 256, world=4, device=((12, 0), 188), transport="shm")
    assert c.definition == "AllReduceNcclTree_v1" and c.statics == {"CHAIN": TP4} and c.runs == TA.NCCL_TREE_RUNS
    for miss in ({"M": 257}, {"M": 0}, {"N": 4096}, {"world": 8}, {"world": 2}, {"device": ("9.0", 132)}, {"device": None},
                 {"transport": None}, {"route": "ca_comm"}):
        kw = {"N": 8192, "route": "pynccl_comm", "M": 1, **on, **miss}
        assert TA.covered(TA.BATCH_INVARIANT, kw.pop("N"), kw.pop("route"), kw.pop("M"), **kw) is None, miss
    defn, statics = TT.route_binding(c, 4, 256, 8192)
    assert defn is TA.AllReduceNcclTree and statics == {"WORLD": 4, "SIZE": 256 * 8192, "CHAIN": TP4}
    with pytest.raises(ValueError, match="setting"):
        TA.covered("bi", 8192, "pynccl_comm", 1, **on)


def test_an_h200_route_is_keyed_on_the_capture_nodes_device() -> None:
    """Every H200 entry covers its calls whatever the caller's transport, and only at world 8; one no node record keys, at
    `CAPTURE_DEVICE` or a device the caller does not name, and not on another GPU; a node record's, only at its device and its
    stated tree, and stated none only `UNSTATED_NODE`'s, at its device or one the caller does not name."""
    for c in (c for c in TA.CAPTURED if c.setting in TA.SETTINGS and c.device == TA.CAPTURE_DEVICE):
        assert (c.world, c.transport) == (8, None)
        if c.node is None:
            assert c.device == TA.CAPTURE_DEVICE == TA.UNSTATED_NODE[0]
            for device, transport in ((None, None), (TA.CAPTURE_DEVICE, None), (TA.CAPTURE_DEVICE, "shm")):
                assert TA.covered(c.setting, c.N, c.route, c.lo, device=device, transport=transport) is c
            assert TA.covered(c.setting, c.N, c.route, c.lo, device=TA.RTX_PRO_6000, transport="shm") is None
        else:
            trees, ftz = c.node
            for transport in (None, "shm"):
                assert TA.covered(c.setting, c.N, c.route, c.lo, device=c.device, transport=transport, trees=trees, ftz=ftz) is c
            for device in (None, TA.RTX_PRO_6000):
                assert TA.covered(c.setting, c.N, c.route, c.lo, device=device, trees=trees, ftz=ftz) is None
            assert TA.covered(c.setting, c.N, c.route, c.lo, device=c.device, trees=trees, ftz=not ftz) is None
            for device in (None, c.device):
                assert (TA.covered(c.setting, c.N, c.route, c.lo, device=device) is c) == (c.node == TA.UNSTATED_NODE[1:])
            assert TA.covered(c.setting, c.N, c.route, c.lo, device=TA.RTX_PRO_6000) is None
        assert TA.covered(c.setting, c.N, c.route, c.lo, world=4) is None


def test_symmetric_memorys_sizes_are_registered_for_the_capture_nodes_device_only() -> None:
    """vLLM's symmetric-memory sizes are registered at the capture node's capability and 8 ranks; a device or world the registry
    has none for is refused by name where the dispatch reads them, and not where FlashInfer's all-reduce takes the call first."""
    s = TA.settings_of(False, {})
    assert TA.symm_sizes() == TA.symm_sizes(TA.CAPTURE_DEVICE) == (TA.CUSTOM_SYMM_MAX_BYTES, TA.SYMM_MEM_MAX_BYTES)
    assert TA.served_route(s, 256, H, device=TA.CAPTURE_DEVICE) == TA.served_route(s, 256, H) == ("defaults", "symm_mem_comm")
    synthetic = ("99.0", 7)
    for device, world, cc in ((synthetic, 8, "99.0"), (TA.CAPTURE_DEVICE, 4, TA.CAPTURE_DEVICE[0])):
        with pytest.raises(KeyError, match=rf"no registered vLLM all-reduce sizes .* at {world} ranks of cc {cc}"):
            TA.served_route(s, 256, H, device=device, world=world)
    assert TA.served_route(s, 1, H, device=synthetic) == ("defaults", "fi_ar_comm")


def test_the_chain_is_checked() -> None:
    assert TA.nccl_chain([2, 0, 3, 1], 4) == (2, 0, 3, 1)
    for bad in ((0, 1, 2), (0, 1, 2, 2), (0, 1, 2, 4), (True, 0, 2, 3), (0.0, 1, 2, 3)):
        with pytest.raises(ValueError, match="CHAIN"):
            TA.nccl_chain(bad, 4)
    with pytest.raises(ValueError, match="CHAIN"):
        E.evaluate(bind(TA.AllReduceNcclTreeCoordinate, WORLD=4, CHAIN=(0, 1, 2)), [0] * 4)
    with pytest.raises(ValueError):
        E.evaluate(bind(TA.AllReduceNcclTreeCoordinate, WORLD=1, CHAIN=(0,)), [0])


def test_hadd2_is_one_bf16_rounding_of_the_sum() -> None:
    """`hadd_bf16` is torch's bf16 add (the f32 sum rounded once to bf16) on every special pair and on random and cancelling words,
    but for the NaN word: 0x7FFF for ``__hadd2``, torch's 0x7FC0."""
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(31)
    ab = np.concatenate([np.array(list(itertools.product(SPECIALS, repeat=2)), np.uint16), _rows(rng, 20000, 2)])
    t = lambda w: torch.from_numpy(w.astype(np.int16)).view(torch.bfloat16)  # noqa: E731
    want = (t(ab[:, 0]) + t(ab[:, 1])).view(torch.int16).numpy().view(np.uint16)
    got = K.hadd_bf16(ab[:, 0], ab[:, 1])
    nan = (want & 0x7FFF) > 0x7F80
    assert (got[~nan] == want[~nan]).all() and (got[nan] == 0x7FFF).all() and nan.sum() > 0


@pytest.mark.parametrize("chain", [(0, 1), (1, 0), TP4, (2, 0, 3, 1), (3, 2, 1, 0), (0, 1, 2, 3, 4, 5, 6, 7)])
def test_nccl_tree_coordinate_is_the_chain_of_hadd2(chain) -> None:
    W = len(chain)
    x = _rows(np.random.default_rng(40 + W + chain[0]), 1500, W)
    got = _out(E.evaluate_batch(bind(TA.AllReduceNcclTreeCoordinate, WORLD=W, CHAIN=chain), x), len(x)).reshape(-1)
    assert (got == K.nccl_tree_rows(x.T, chain)).all()


def test_nccl_tree_rows_are_the_kernels_sums_and_the_chain_is_observable() -> None:
    """Each element is the chain's sum, wherever it sits; the TP4 chain differs from the reversed one and from one rounding of the
    exact sum on random words, so CHAIN is not vacuous."""
    rng = np.random.default_rng(41)
    parts = np.concatenate([rng.integers(0, 1 << 16, (40, 4, 24)), SPECIALS[rng.integers(0, len(SPECIALS), (10, 4, 24))]])
    parts = parts.astype(np.uint16)
    got = _out(E.evaluate_batch(bind(TA.AllReduceNcclTree, WORLD=4, SIZE=24, CHAIN=TP4), parts), len(parts))
    assert (got == np.stack([K.nccl_tree_rows(p, TP4) for p in parts])).all()
    x = _bf16(rng, (4, 20000))
    down, up = K.nccl_tree_rows(x, TP4), K.nccl_tree_rows(x, TP4[::-1])
    f32 = K._bf16_value(x).sum(axis=0).astype(np.float32).view(np.uint32).astype(np.uint64)
    once = ((f32 + 0x7FFF + ((f32 >> 16) & 1)) >> 16).astype(np.uint16)
    assert (down != up).sum() > 100 and (down != once).sum() > 100


# --- on bits ---------------------------------------------------------------------------------------------------------------

def _agree(target, x) -> None:
    word = TR.word_of(target)
    got, want = _out(BS.evaluate_words(target, x), len(x)), _out(E.evaluate_batch(word, x), len(x))
    bad = np.flatnonzero((got != want).any(axis=1))
    assert not bad.size, f"{target.id}: {bad.size} of {len(x)} rows differ from {word.id}, first {bad[:5]}"


def test_the_word_views() -> None:
    assert TR.word_of(bind(BA.AllReduceMnnvl, WORLD=8, N=8, SHOT=1)).id == "AllReduceMnnvl_v1{WORLD=8,N=8,SHOT=1}"
    assert TR.word_of(bind(BA.AllReduceMnnvlCoordinate, WORLD=8, SHOT=2)).id == "AllReduceMnnvlCoordinate_v1{WORLD=8,SHOT=2}"
    assert TR.word_of(bind(BA.AllReduceCustom, WORLD=8, SIZE=64, STAGE=2)).id == "AllReduceCustom_v1{WORLD=8,SIZE=64,STAGE=2}"
    assert SW.boolean_version(bind(TA.AllReduceMnnvl, WORLD=8, N=8, SHOT=1)).id == "AllReduceMnnvl_v2{WORLD=8,N=8,SHOT=1}"
    assert SW.boolean_version(bind(TA.AllReduceCustom, WORLD=8, SIZE=64, STAGE=1)).id == "AllReduceCustom_v2{WORLD=8,SIZE=64,STAGE=1}"
    assert TR.word_of(bind(BA.AllReduceNcclTree, WORLD=4, SIZE=8, CHAIN=TP4)).id == "AllReduceNcclTree_v1{WORLD=4,SIZE=8,CHAIN=(0,1,2,3)}"
    assert TR.word_of(bind(BA.AllReduceNcclTreeCoordinate, WORLD=4, CHAIN=(2, 0, 3, 1))).id == \
        "AllReduceNcclTreeCoordinate_v1{WORLD=4,CHAIN=(2,0,3,1)}"
    assert SW.boolean_version(bind(TA.AllReduceNcclTree, WORLD=4, SIZE=8, CHAIN=TP4)).id == "AllReduceNcclTree_v2{WORLD=4,SIZE=8,CHAIN=(0,1,2,3)}"


def test_coordinates_on_every_special_pair() -> None:
    grid = np.array(list(itertools.product(SPECIALS, repeat=2)), np.uint16)
    for shot in (1, 2):
        _agree(bind(BA.AllReduceMnnvlCoordinate, WORLD=2, SHOT=shot), grid)
    for start in (0, 1):
        _agree(bind(BA.AllReduceCustomCoordinate, WORLD=2, START=start), grid)
    for chain in ((0, 1), (1, 0)):
        _agree(bind(BA.AllReduceNcclTreeCoordinate, WORLD=2, CHAIN=chain), grid)


def test_the_nccl_tree_coordinate_on_every_special_quadruple() -> None:
    """All 17^4 tuples of special words through the TP4 chain on bits, against the numpy model; random and cancelling rows against
    the word Definition."""
    grid = np.array(list(itertools.product(SPECIALS, repeat=4)), np.uint16)
    target = bind(BA.AllReduceNcclTreeCoordinate, WORLD=4, CHAIN=TP4)
    got = _out(BS.evaluate_words(target, grid), len(grid)).reshape(-1)
    assert (got == K.nccl_tree_rows(grid.T, TP4)).all()
    for chain in (TP4, (2, 0, 3, 1)):
        _agree(bind(BA.AllReduceNcclTreeCoordinate, WORLD=4, CHAIN=chain), _rows(np.random.default_rng(50 + chain[0]), 3000, 4))


@pytest.mark.slow
@pytest.mark.parametrize("shot", [1, 2])
def test_mnnvl_coordinate_on_rows(shot: int) -> None:
    _agree(bind(BA.AllReduceMnnvlCoordinate, WORLD=8, SHOT=shot), _rows(np.random.default_rng(80 + shot), 5000, 8))


@pytest.mark.parametrize("start", [0, 3, 7])
def test_custom_coordinate_on_rows(start: int) -> None:
    _agree(bind(BA.AllReduceCustomCoordinate, WORLD=8, START=start), _rows(np.random.default_rng(90 + start), 5000, 8))


@pytest.mark.slow
def test_rows_on_bits() -> None:
    rng = np.random.default_rng(5)
    _agree(bind(BA.AllReduceMnnvl, WORLD=8, N=8, SHOT=2), rng.integers(0, 1 << 16, (300, 8, 8)).astype(np.uint16))
    for stage in (1, 2):
        _agree(bind(BA.AllReduceCustom, WORLD=8, SIZE=64, STAGE=stage), rng.integers(0, 1 << 16, (40, 8, 64)).astype(np.uint16))
    _agree(bind(BA.AllReduceNcclTree, WORLD=4, SIZE=8, CHAIN=TP4), rng.integers(0, 1 << 16, (300, 4, 8)).astype(np.uint16))


#: id -> (And, Xor, Not gates, standalone program digest)
PINS = {
    "AllReduceMnnvlCoordinate_v2{WORLD=8,SHOT=1}": (5488, 8487, 918, "65fe51db62680235c1f16b38f74b263b3bf1dd767f818d761c2dd535e16f216c158683006474c295a89d7913a71df0f6cf3c763f799e8ab36b3f0a59d2ed5256"),
    "AllReduceMnnvlCoordinate_v2{WORLD=8,SHOT=2}": (5489, 8487, 918, "1097b9ec0195705d088b23e83de17df84ecca257eb1422d4fab523451f8ce1cb56c7591c0fa555e8ee2ec7d566dd2a8c6a50aa9834ced7753ab682f88c810f5d"),
    "AllReduceCustomCoordinate_v2{WORLD=8,START=0}": (5211, 8375, 918, "ea5d1948de50e84be956c03ebec40aa78ee3001c07ed326616e928643381253b2948468bbccddb62360a19980b0bc853e0e3446eccc4be367f501318ad37612f"),
    "AllReduceMnnvl_v2{WORLD=8,N=8,SHOT=1}": (43904, 67896, 7344, "62b5e80100eb64308c11c0026667ee3520834d10ac10850369b147d58387cfd04da7aa6ff1f99b9673bd1a846a699a989c4de9b2650961e1ba4529f5aefb3512"),
    "AllReduceCustom_v2{WORLD=8,SIZE=64,STAGE=2}": (333504, 536000, 58752, "d94749785440d7c40b2413ced482495c5bc1553ef9f8461c2591b3bbc63563879c6ca6a9c56feacbba1cf2e5a9c60d426681eceedeb86f22f33a08d3853d5833"),
    "AllReduceNcclTreeCoordinate_v2{WORLD=4,CHAIN=(0,1,2,3)}": (2151, 3183, 366, "3dc0c7e5a068acff1b170ad6a056e22c42428bfdc35491bf04797567eb97b6e6643fdaec71cf7fb1aec7beebc4430fe2a491b208499c5e756148a70836f03188"),
    "AllReduceNcclTree_v2{WORLD=4,SIZE=8,CHAIN=(0,1,2,3)}": (17208, 25464, 2928, "f99bb0610e605298d47314577cf9b3af24a4d31df001597e8035483808271f9249a26af76a775f7228301bd18cdb6efd95ba6efc9ba1bbd1a2118c7b9070e501"),
}
TARGETS = [bind(BA.AllReduceMnnvlCoordinate, WORLD=8, SHOT=1), bind(BA.AllReduceMnnvlCoordinate, WORLD=8, SHOT=2),
           bind(BA.AllReduceCustomCoordinate, WORLD=8, START=0), bind(BA.AllReduceMnnvl, WORLD=8, N=8, SHOT=1),
           bind(BA.AllReduceCustom, WORLD=8, SIZE=64, STAGE=2), bind(BA.AllReduceNcclTreeCoordinate, WORLD=4, CHAIN=TP4),
           bind(BA.AllReduceNcclTree, WORLD=4, SIZE=8, CHAIN=TP4)]


@pytest.mark.parametrize("target", [pytest.param(t, marks=pytest.mark.slow) if t.id == "AllReduceCustom_v2{WORLD=8,SIZE=64,STAGE=2}" else t for t in TARGETS],
                         ids=lambda t: t.id)
def test_pinned_counts_and_digests(target) -> None:
    ands, xors, nots, digest = PINS[target.id]
    assert BL.is_boolean(target)
    assert BS.compile(target).counts == {"and": ands, "xor": xors, "not": nots}
    prog, _ = standalone_call(target)
    desc = codec.encode_program(prog)
    assert codec.program_digest(desc) == digest
    back = codec.decode_program(json.loads(codec.canonical_json(desc)), REGISTRY)
    assert back.gates == prog.gates and codec.program_digest(codec.encode_program(back)) == digest


@pytest.mark.slow
@pytest.mark.parametrize("target", [bind(BA.AllReduceMnnvl, WORLD=8, N=3, SHOT=1), bind(BA.AllReduceCustom, WORLD=4, SIZE=32, STAGE=2),
                                    bind(BA.AllReduceNcclTree, WORLD=4, SIZE=3, CHAIN=(2, 0, 3, 1))], ids=lambda t: t.id)
def test_rows_pass_the_word_querys_cut_check(target) -> None:
    prog, _ = standalone_call(target)
    assert PO.verify(PO.build(prog, PO.query(16, 32)), prog).ok
