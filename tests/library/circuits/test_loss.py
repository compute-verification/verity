"""`operations.training.loss`: its reference against the numpy models of the Definitions it replaces, its gates against its
reference, its lowering against the replaced Boolean Definitions' pinned digests, and its launch rule."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation.bits import evaluate_words

from operations.training import loss as L
from operations.training import loss_reference as R
from tests.library.circuits import lowering_compare as LC

OLD = Path(__file__).parents[3] / "library/circuits/op_circuits/registry"
V = 12288
INVALID = 0xFFFFFF9C
F32_SPECIALS = np.array([0, 0x80000000, 1, 0x80000001, 0x7F7FFFFF, 0xFF7FFFFF, 0x7F800000, 0xFF800000, 0x7FC00000, 0xFFC00001,
                         0x3F800000, 0xBF800000], np.uint32)


def _pin(module: str, key: str) -> dict:
    return json.loads((OLD / f"{module}.circuit-check.json").read_text())["definitions"][key]


def _f32(a) -> np.ndarray:
    return np.asarray(a, np.float32).view(np.uint32)


def _bf16(a) -> np.ndarray:
    return (_f32(a) >> 16).astype(np.uint16)


def _ev(d, *args) -> np.ndarray:
    return np.asarray(evaluate_words(d, *args), np.uint64)


def _same(got, want) -> None:
    got, want = np.asarray(got, np.uint64), np.asarray(want, np.uint64)
    assert got.shape == want.shape and (got == want).all(), np.argwhere(got != want)[:5]


def _logits(rng, rows: int = 1) -> np.ndarray:
    """Normal rows, the last with a NaN, +inf, -inf and the bf16 extremes."""
    x = _bf16(rng.normal(0, 3, (rows, V)))
    x[-1, [77, 5000, 1, 4096, 8191]] = [0x7FC1, 0x7F80, 0xFF80, 0x7F7F, 0xFF7F]
    return x


def _labels(rng, rows: int) -> np.ndarray:
    t = rng.integers(0, V, rows).astype(np.uint32)
    t[::7], t[1] = INVALID, V
    return t


# --- the reference against the replaced numerics -------------------------------------------------------------------------------

def test_the_reference_is_the_replaced_numerics():
    """One row of 12,288 logits, the least the kernel runs at: about 8 s, most of it compiling each side's expf and logf."""
    from op_circuits.numerics import torch_blocks as TB
    from op_circuits.numerics import torch_kernels as TK

    rng = np.random.default_rng(1)
    x = _logits(rng)
    t = np.array([4096 * 2 + 128 * 31 + 127], np.uint32)
    got = R.row(x, t)
    _same(got, np.stack(TB.row(x, t), 1))
    g = np.array([0xB9800000], np.uint32)
    _same(R.row_backward(x, t, got[:, 0], got[:, 1], g), TB.row_backward(x, t, got[:, 0], got[:, 1], g))
    lp, tt = -_f32(rng.uniform(0, 12, (2, 40))) & 0xFFFFFFFF, np.stack([_labels(rng, 40) for _ in range(2)])
    for reduction in L.REDUCTIONS:
        want = [TK.nll_loss(lp[r], tt[r], V, reduction == "mean") for r in range(2)]
        _same(R.nll_loss(lp, tt, V, reduction), want)
        _same(R.nll_loss_backward(F32_SPECIALS, F32_SPECIALS[::-1].copy(), reduction),
              [TK.nll_loss_backward(a, b, reduction == "mean") for a, b in zip(F32_SPECIALS, F32_SPECIALS[::-1])])


def test_the_reference_log_softmax_is_the_replaced_definition():
    from verity.circuits.evaluation.reference import evaluate

    from op_circuits.registry import ref_prims

    rng = np.random.default_rng(2)
    x = np.concatenate([_f32(rng.normal(0, 3, (3, 16))), rng.choice(F32_SPECIALS, (1, 16))])
    for f, words in (("f32", x), ("bf16", (x >> 16).astype(np.uint16))):
        for r in words:
            want = evaluate(bind(ref_prims.LogSoftmaxRef, N=16, DT=f), r.tolist())
            assert evaluate(bind(L.ReferenceLogSoftmax, width=16, format=f), r.tolist()) == want
            assert tuple(int(v) for v in R.reference_log_softmax(r, f)) == want


# --- the gates against the reference -------------------------------------------------------------------------------------------

def test_a_tiles_max_and_the_row_end_are_the_reference():
    rng = np.random.default_rng(3)
    tiles = R.tiles(_logits(rng, 2))
    for w in (0, 31):
        _same(_ev(bind(L.LogSoftmaxTileMax, width=V), tiles[:, w]).reshape(-1), R.tile_max(tiles[:, w]))
    m = np.concatenate([_f32(rng.normal(0, 3, (6, 32))), rng.choice(F32_SPECIALS, (2, 32))])
    s = np.concatenate([_f32(rng.uniform(0, 400, (6, 32))), rng.choice(F32_SPECIALS, (2, 32))])
    xt = np.concatenate([_bf16(rng.normal(0, 3, 4)), np.array([0x7FFF, 0x7F80, 0x8000, 0xFF7F], np.uint16)])
    _same(_ev(L.CrossEntropyRowEnd, m, s, xt), R.row_end(m, s, xt))


@pytest.mark.parametrize("reduction", L.REDUCTIONS)
def test_the_loss_and_its_gradient_are_the_reference(reduction):
    rng = np.random.default_rng(4)
    lp = -_f32(rng.uniform(0, 12, (4, 16))) & 0xFFFFFFFF
    lp[1, 3], lp[2] = 0x7FC00000, 0x80000000
    t = np.stack([_labels(rng, 16) for _ in range(4)])
    t[3] = INVALID
    _same(_ev(bind(L.NllLoss, rows=16, width=V, reduction=reduction), lp, t), R.nll_loss(lp, t, V, reduction))
    g, tw = F32_SPECIALS, F32_SPECIALS[::-1].copy()
    got = _ev(bind(L.NllLossBackward, reduction=reduction), *((g, tw) if reduction == "mean" else (g,))).reshape(-1)
    _same(got, R.nll_loss_backward(g, tw, reduction))


def test_the_targets_and_an_elements_gradient_are_the_reference():
    t = np.array([0, 127, 128, 4095, 4096, 4096 + 128 * 5 + 3, V - 1, V, INVALID, 0xFFFFFFFF], np.uint32)
    g = np.full(len(t), 0xB9800000, np.uint32)
    g[1:4] = [0x80000000, 0x7FC00001, 0]
    _same(_ev(bind(L.CrossEntropyTargets, width=V), t, g), R.targets(t, g, V))
    for w in (0, 5):
        cols = L.tile_columns(V, w)
        pos = R.targets(t, g, V)[:, w]
        assert all(p == R.NO_POSITION or cols[p] == x for p, x in zip(pos, t))
    rng = np.random.default_rng(5)
    n = 64
    x = np.concatenate([_bf16(rng.normal(0, 3, n - 4)), np.array([0x7FC1, 0x7F80, 0xFF80, 0x8000], np.uint16)])
    hit = rng.integers(0, 2, n).astype(np.uint8)
    mx, ls = rng.choice(np.array([0x40A00000, 0x41000000, 0x7F800000], np.uint32), n), np.full(n, 0x41140000, np.uint32)
    s, gr = rng.choice(F32_SPECIALS, n), np.full(n, 0xB9800000, np.uint32)
    _same(_ev(L.CrossEntropyElementBackward, x, hit, mx, ls, s, gr).reshape(-1), R.element_backward(x, hit, mx, ls, s, gr))


@pytest.mark.slow
def test_a_tiles_sum_and_gradient_are_the_reference():
    """The two tile Definitions that run expf on each of a tile's 384 logits, traced and evaluated: about 16 s."""
    rng = np.random.default_rng(6)
    x = _logits(rng, 2)
    tiles = R.tiles(x)
    m = np.stack([R.tile_max(tiles[:, w]) for w in range(32)], 1)
    _same(_ev(bind(L.LogSoftmaxTileSumExp, width=V), tiles[:, 7], m).reshape(-1), R.tile_sum_exp(tiles[:, 7], m))
    t = np.array([4096 + 128 * 7 + 2, INVALID], np.uint32)
    g = np.array([0xB9800000, 0xB9800000], np.uint32)
    mx, ls = R.row(x, t)[:, 0], np.full(2, 0x41140000, np.uint32)
    tg = R.targets(t, g, V)
    got = _ev(bind(L.CrossEntropyTileBackward, width=V), tiles[:, 7], tg[:, 7], mx, ls, tg[:, 32], g)
    _same(got, R.tiles(R.row_backward(x, t, mx, ls, g))[:, 7])


# --- the lowering against the replaced Definitions' pins -----------------------------------------------------------------------

@pytest.mark.parametrize("old,new", [
    ("LogSoftmaxAt_v1", L.LogSoftmaxElement),
    ("LogSoftmaxLaneMax_v1{KL=3}", bind(L.LogSoftmaxGroupMax, vectors=3)),
    ("LogSoftmaxNllSlots_v1{V=12288}", bind(L.CrossEntropyTargets, width=V)),
    ("NllLossTorchBackward_v1{MEAN=0}", bind(L.NllLossBackward, reduction="sum")),
    ("NllLossTorchBackward_v1{MEAN=1}", bind(L.NllLossBackward, reduction="mean")),
    ("NllLossTorch_v1{M=16,V=12288,MEAN=0}", bind(L.NllLoss, rows=16, width=V, reduction="sum")),
], ids=lambda a: a if isinstance(a, str) else "")
def test_lowering_is_the_replaced_definitions(old, new):
    got = LC.lower(new)
    assert (got.ands, got.type) == (_pin("torch_loss", old)["and"], _pin("torch_loss", old)["type"]), old


# --- the launch rule and the refusals ------------------------------------------------------------------------------------------

def test_the_launch_rule():
    cuda = dict(device="cuda", source_dtype="bfloat16")
    assert L.launch("aten._log_softmax", (8, 16), "float32", device="cpu") == bind(L.ReferenceLogSoftmax, width=16, format="f32")
    assert L.launch("aten._log_softmax", (256, 49152), "float32", **cuda) == bind(L.CrossEntropyRow, width=49152)
    assert L.launch("aten._log_softmax_backward_data", (256, 49152), "float32", **cuda) == bind(L.CrossEntropyRowBackward,
                                                                                               width=49152)
    assert L.launch("aten.nll_loss_forward", (256, 49152), "float32", device="cuda") == bind(L.NllLoss, rows=256, width=49152,
                                                                                            reduction="mean")
    assert L.launch("aten.nll_loss_backward", (256, 49152), "float32", device="cuda", reduction=2) == bind(L.NllLossBackward,
                                                                                                          reduction="sum")
    for op, shape, kw in [("aten._log_softmax", (8, 4096), cuda), ("aten._log_softmax", (8, 12288), {"device": "cuda"}),
                          ("aten.nll_loss_forward", (8, V), {"device": "cuda"}),
                          ("aten.nll_loss_forward", (16, V), {"device": "cuda", "reduction": 0}),
                          ("aten.nll_loss_forward", (16, V), {"device": "cuda", "ignore_index": 3}),
                          ("aten.nll_loss_backward", (16, V), {"device": "cpu"})]:
        with pytest.raises(ValueError):
            L.launch(op, shape, "float32", **kw)


@pytest.mark.parametrize("d,statics", [
    (L.LogSoftmaxTileMax, {"width": 8192}), (L.LogSoftmaxTileMax, {"width": 12289}), (L.LogSoftmaxGroupMax, {"vectors": 2}),
    (L.LogSoftmaxGroupSumExp, {"vectors": 0}), (L.NllLoss, {"rows": 15, "width": V, "reduction": "mean"}),
    (L.NllLoss, {"rows": 16, "width": V, "reduction": "none"}), (L.NllLossBackward, {"reduction": 1}),
    (L.CrossEntropyTargets, {"width": 100}), (L.CrossEntropyRow, {"width": 4096}),
    (L.CrossEntropyRowBackward, {"width": 12289}), (L.ReferenceLogSoftmax, {"width": 0, "format": "f32"}),
], ids=lambda a: getattr(a, "name", repr(a)))
def test_the_refusals(d, statics):
    with pytest.raises(ValueError):
        bind(d, **statics).signature()
