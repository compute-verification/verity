"""`registry.tp_allreduce_trtllm` and `tp_allreduce_ring` on 8x B300 (cc 10.3, 148 SMs), GLM-5.3 TP8 without multicast: FlashInfer's
trtllm all-reduce, its fused residual add + RMSNorm and NCCL's ring agree with `tp_allreduce_check`'s numpy models on random,
special and cancelling words, and with words 8 B300s computed (`data/tp_allreduce_b300_words.npz`,
`data/tp_allreduce_b300_fused_words.npz`), each of which another order, accumulator, flush, -0 rule, cluster, contraction or ring
position gets wrong; the node record's dispatch routes each size to the kernel vLLM d9105ea80 launched there."""
from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pytest
from verity.circuits import evaluation as E
from verity.circuits.defs import bind

from tests.program.test_tp_allreduce import SPECIALS, _fused_cases, _out, _rows
from verity_vllm.definitions.registry import tp_allreduce as TA
from verity_vllm.definitions.registry import tp_allreduce_check as K
from verity_vllm.definitions.registry import tp_allreduce_nodes as TN
from verity_vllm.definitions.registry import tp_allreduce_ring as TR
from verity_vllm.definitions.registry import tp_allreduce_trtllm as TT

H = 6144
B300 = ("10.3", 148)
#: rank 0's output words of the capture's standalone calls at N=6144 (its seeds' operands, `glm53_tp8_allreduce_capture_gpu.tokens`):
#: per case M43 (one-shot), M256 and M5461 (two-shot), M5462 and M8192 (NCCL's ring on 32 channels), ``M{M}_index`` the
#: elements' offsets in the call, ``M{M}_parts`` (8, n) the ranks' words, ``M{M}_out`` the word the device wrote
WORDS = Path(__file__).parent / "data" / "tp_allreduce_b300_words.npz"
#: one token per shot of the capture's fused calls at N=6144 (`glm53_tp8_allreduce_capture_gpu.make_operands`): ``S{shot}_parts``
#: (8, N), ``_res`` and ``_w`` its residual and weight, ``_cluster`` its launch's, ``_normed`` and ``_residual`` the words rank 0 wrote
FUSED_WORDS = Path(__file__).parent / "data" / "tp_allreduce_b300_fused_words.npz"
EPS = 1e-5


@pytest.mark.parametrize("world,shot,fp32acc", list(itertools.product((2, 8), (1, 2), (False, True))))
def test_trtllm_coordinate_is_the_kernels_sum(world: int, shot: int, fp32acc: bool) -> None:
    x = _rows(np.random.default_rng(world * 10 + shot + 5 * fp32acc), 1500, world)
    d = bind(TT.AllReduceTrtllmCoordinate, WORLD=world, SHOT=shot, FP32ACC=fp32acc)
    assert (_out(E.evaluate_batch(d, x), len(x)).reshape(-1) == K.trtllm_rows(x.T, shot, fp32acc)).all()


def test_trtllm_one_shot_reads_negative_zero_as_zero() -> None:
    col = [0x8000] * 8
    got = [E.evaluate(bind(TT.AllReduceTrtllmCoordinate, WORLD=8, SHOT=s, FP32ACC=False), col)[0] for s in (1, 2)]
    assert got == [0x0000, 0x8000] == [int(K.trtllm_rows(np.array(col, np.uint16)[:, None], s)[0]) for s in (1, 2)]


@pytest.mark.parametrize("shot", [1, 2])
def test_trtllm_rows_are_the_kernels_sums(shot: int) -> None:
    rng = np.random.default_rng(shot)
    parts = np.concatenate([rng.integers(0, 1 << 16, (20, 8, 24)), SPECIALS[rng.integers(0, len(SPECIALS), (10, 8, 24))]])
    parts = parts.astype(np.uint16)
    got = _out(E.evaluate_batch(bind(TT.AllReduceTrtllm, WORLD=8, N=24, SHOT=shot, FP32ACC=False), parts), len(parts))
    assert (got == np.stack([K.trtllm_rows(p, shot) for p in parts])).all()


@pytest.mark.parametrize("shot,N,cluster,fma", [(1, 256, 1, True), (2, 256, 1, False), (1, 512, 2, False), (2, 512, 2, True),
                                                (2, 1536, 2, True)])
def test_trtllm_fused_norm_is_the_kernels(shot: int, N: int, cluster: int, fma: bool) -> None:
    rng = np.random.default_rng(N + shot + cluster)
    parts, res, w = _fused_cases(rng, 2, N)
    want_out, want_r = K.trtllm_norm_rows(parts, res, w, shot, cluster, 1e-5, fma)
    d = bind(TT.AllReduceRmsNormTrtllm, WORLD=8, N=N, SHOT=shot, CLUSTER=cluster, EPS=1e-5, FMA=fma)
    for m in range(res.shape[0]):
        got = np.array(E.evaluate(d, parts[:, m].reshape(-1).tolist(), res[m].tolist(), w.tolist()), np.uint16)
        assert (got[:N] == want_out[m]).all() and (got[N:] == want_r[m]).all(), m


@pytest.mark.parametrize("shot", [1, 2])
def test_trtllm_fused_norm_is_the_b300s_words(shot: int) -> None:
    """At its shot and cluster, with every square an FFMA and the + EPS contracted, the fused call's token is the device's normed
    and residual words, which at least six of the seven other clusters and contractions get wrong."""
    w = np.load(FUSED_WORDS)
    parts, res, wt = w[f"S{shot}_parts"], w[f"S{shot}_res"], w[f"S{shot}_w"]
    normed, resid, cluster = w[f"S{shot}_normed"], w[f"S{shot}_residual"], int(w[f"S{shot}_cluster"])
    d = bind(TT.AllReduceRmsNormTrtllm, WORLD=8, N=H, SHOT=shot, CLUSTER=cluster, EPS=EPS, FMA=True)
    got = np.array(E.evaluate(d, parts.reshape(-1).tolist(), res.tolist(), wt.tolist()), np.uint16)
    assert (got[:H] == normed).all() and (got[H:] == resid).all()

    def norm(c: int, f: bool) -> np.ndarray:
        return K.trtllm_norm_rows(parts[:, None], res[None], wt, shot, c, EPS, f)[0][0]

    assert sum((norm(c, f) != normed).any() for c in (1, 2, 4, 8) for f in (True, False) if (c, f) != (cluster, True)) >= 6


@pytest.mark.parametrize("ring,size,channels", [(tuple(range(8)), 64, 2), ((0, 2, 3, 1, 5, 6, 4, 7), 200, 2),
                                                ((7, 6, 5, 4, 3, 2, 1, 0), 1000, 3)])
def test_nccl_ring_rows_are_the_kernels_sums(ring, size: int, channels: int) -> None:
    """Every case has a run finished at each of at least seven ring positions, so each position's chain is exercised."""
    assert len({c for _, _, c in TR.nccl_ring_runs(8, size, channels)}) >= 7
    rng = np.random.default_rng(size)
    parts = np.concatenate([rng.integers(0, 1 << 16, (6, 8, size)), SPECIALS[rng.integers(0, len(SPECIALS), (2, 8, size))]])
    parts = parts.astype(np.uint16)
    d = bind(TR.AllReduceNcclRing, WORLD=8, SIZE=size, RING=ring, CHANNELS=channels)
    got = _out(E.evaluate_batch(d, parts), len(parts))
    assert (got == np.stack([K.nccl_ring_rows(p, ring, channels) for p in parts])).all()


def test_the_ring_is_checked() -> None:
    for bad in ((0, 1, 2), (0, 1, 2, 2, 4, 5, 6, 7), (True, 1, 2, 3, 4, 5, 6, 7)):
        with pytest.raises(ValueError, match="each once"):
            TR.nccl_ring(bad, 8)


def test_a_stated_route_is_trtllms_shot_and_nccls_probes() -> None:
    """`check_stated` takes a trtllm route whose SHOT is `trtllm_shot`'s at its every M and a ring whose layout is its probes', and
    refuses a SHOT that changes inside the route, another ring, and a ring on a node whose NCCL does not add in bf16."""
    layout = TR.nccl_ring_layout(range(8), 8, 7 * 8, 2)
    trees = list(dict.fromkeys(t for _, _, t in layout))
    probe = {"N": 8, "M": 7, "runs": [[lo, hi, trees.index(t)] for lo, hi, t in layout], "trees": trees}
    rec = {"world": 8, "nccl": {"fit": "bf16", "sizes": [probe]},
           "routes": [{"route": "fi_ar_comm", "N": H, "lo": 1, "hi": 224, "statics": {"SHOT": 1}},
                      {"route": "fused", "N": H, "lo": 171, "hi": 341, "statics": {"SHOT": 2, "CLUSTER": 1, "FMA": True}},
                      {"route": "pynccl_comm", "N": 8, "lo": 7, "hi": 7, "statics": {"RING": list(range(8)), "CHANNELS": 2}}]}
    assert TT.check_stated(rec) is rec
    for i, change, match in ((0, {"hi": 225}, "SHOT 1 is not trtllm's"), (1, {"lo": 170}, "SHOT 2 is not trtllm's"),
                             (2, {"statics": {"RING": [1, 0, 2, 3, 4, 5, 6, 7], "CHANNELS": 2}}, "do not decode as RING")):
        bad = {**rec, "routes": [r | change if j == i else r for j, r in enumerate(rec["routes"])]}
        with pytest.raises(ValueError, match=match):
            TT.check_stated(bad)
    with pytest.raises(ValueError, match="bf16"):
        TT.check_stated({**rec, "nccl": {**rec["nccl"], "fit": "f32"}})


@pytest.mark.parametrize("M,shot", [(43, 1), (256, 2), (5461, 2)])
def test_trtllm_is_the_b300s_words(M: int, shot: int) -> None:
    w = np.load(WORDS)
    parts, out = w[f"M{M}_parts"], w[f"M{M}_out"]
    assert TT.trtllm_shot(M, H, 8, fused=False) == shot
    d = bind(TT.AllReduceTrtllmCoordinate, WORLD=8, SHOT=shot, FP32ACC=False)
    assert (_out(E.evaluate_batch(d, parts.T), parts.shape[1]).reshape(-1) == out).all()
    assert (K.trtllm_rows(parts, shot) == out).all() and (K.trtllm_rows(parts, shot, True) != out).any()


@pytest.mark.parametrize("M", [5462, 8192])
def test_the_nccl_ring_is_the_b300s_words(M: int) -> None:
    """Each word is the chain of the ring position `nccl_ring_runs` says finishes its offset, and no other position's chain."""
    w = np.load(WORDS)
    idx, parts, out = w[f"M{M}_index"], w[f"M{M}_parts"], w[f"M{M}_out"]
    runs = TR.nccl_ring_runs(8, M * H, 32)
    owner = [next(c for lo, hi, c in runs if lo <= i < hi) for i in idx.tolist()]
    assert set(owner) == set(range(8))
    ring = tuple(range(8))
    for c in range(8):
        d = bind(TA.AllReduceNcclTreeCoordinate, WORLD=8, CHAIN=TR.nccl_ring_chain(ring, c))
        got = _out(E.evaluate_batch(d, parts.T), parts.shape[1]).reshape(-1)
        assert ((got == out) == (np.array(owner) == c)).all(), c



def test_the_b300_nodes_dispatch() -> None:
    """vLLM's defaults at TP8 on the B300 node: FlashInfer's trtllm all-reduce to its workspace's 5461 tokens (one-shot to 224),
    then pynccl's ring to `max_num_batched_tokens`; the custom all-reduce's 8 MiB is inside FlashInfer's and never runs; the fused
    call to 341 tokens, one-shot to 170, its cluster 4, 2 or 1 by M.  Each route is covered at the statics its record states, which
    `check_stated` holds to trtllm's dispatch and NCCL's probes."""
    (b300,) = [r for r in TN.NODE_RECORDS if r["multimem"] is None]
    assert TN.node_key(b300)[:2] == (B300, 8) and TT.check_stated(b300) is b300
    s = TA.settings_of(False, {})
    assert [TA.served_route(s, m, H, device=B300) for m in (1, 224, 225, 5461)] == [("defaults", "fi_ar_comm")] * 4
    assert [TA.served_route(s, m, H, device=B300) for m in (5462, 8192, 16384)] == [("defaults", "pynccl_comm")] * 3
    assert TA.fused_max_tokens(H, 8, B300) == 341
    assert [TT.trtllm_shot(m, H, 8, fused=False) for m in (224, 225)] == [1, 2]
    assert [TT.trtllm_shot(m, H, 8, fused=True) for m in (170, 171)] == [1, 2]
    fused = {m: TA.covered("defaults", H, "fused", m, device=B300).statics for m in (1, 37, 38, 74, 75, 170, 171, 296, 297, 341)}
    assert [(st["SHOT"], st["CLUSTER"], st["FMA"]) for st in fused.values()] == [
        (1, 4, True), (1, 4, True), (1, 2, True), (1, 2, True), (1, 1, True), (1, 1, True), (2, 4, True), (2, 4, True),
        (2, 2, True), (2, 2, True)]
    assert TA.covered("defaults", H, "fused", 342, device=B300) is None
    for m, route, defn in ((43, "fi_ar_comm", TT.AllReduceTrtllm), (5462, "pynccl_comm", TR.AllReduceNcclRing)):
        c = TA.covered("defaults", H, route, m, device=B300)
        assert c is not None and c.device == B300 and c.node is None and TT.route_binding(c, 8, m, H)[0] is defn
    assert TA.covered("defaults", H, "pynccl_comm", 16385, device=B300) is None
