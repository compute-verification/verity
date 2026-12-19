"""`Gather_v1`, `GatherRows_v1` and `GatherSettings_v1`: their reference against the Definitions they replace, their gates against their
reference, and their lowering against the replaced Boolean Definitions' pinned digests."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation.bits import evaluate_words

from operations.select import gather as G
from operations.select import gather_reference as R
from tests.library.circuits import lowering_compare as L

OLD = Path(__file__).parents[3] / "library/circuits/op_circuits/registry"
RNG = np.random.default_rng(5)


def _pin(module: str, key: str) -> dict:
    return json.loads((OLD / f"{module}.circuit-check.json").read_text())["definitions"][key]


def _word(bits: np.ndarray) -> np.ndarray:
    return (bits.astype(np.uint64) << np.arange(bits.shape[-1], dtype=np.uint64)).sum(axis=-1)


@pytest.mark.parametrize("N,K", [(9, 8), (20, 16), (33, 8), (7, 7)])
def test_reference_is_the_replaced_definitions(N, K):
    from op_circuits.registry import dsa_topk as T
    from op_circuits.registry import dsa_topk_mask as M

    masks = RNG.integers(0, 2, size=(16, N))
    sw = R.gather_settings(masks, K)
    rows = RNG.integers(0, 1 << 16, size=(16, N, 2))
    got = R.gather_rows(sw, rows, size=N, k=K, network="butterfly")
    assert R.switches(N, K, "butterfly") == M.butterfly_switches(N, K)
    for i in range(16):
        assert list(sw[i]) == M.butterfly_settings(list(masks[i]), K)
        assert got[i].tolist() == M.butterfly_apply(list(sw[i]), [list(r) for r in rows[i]], K, dead=[0, 0])
        order = RNG.permutation(N)[:K]
        ws = R.waksman_settings(order, N)
        assert ws == T.waksman_settings(order, N)
        assert R.gather_rows(np.array(ws), rows[i], size=N, k=K, network="waksman").tolist() == rows[i][order].tolist()


@pytest.mark.parametrize("network,T_,N,K,W,E", [("butterfly", 9, 9, 8, 2, 16), ("butterfly", 6, 9, 4, 1, 32),
                                                 ("waksman", 9, 9, 8, 2, 16), ("waksman", 7, 7, 5, 3, 8)])
def test_rows_gates_are_the_reference(network, T_, N, K, W, E):
    n, s = 16, R.switches(N, K, network)
    sw = RNG.integers(0, 2, size=(n, s))
    rows = RNG.integers(0, 1 << E, size=(n, N, W), dtype=np.uint64)
    t = bind(G.GatherRows, rows=T_, size=N, k=K, width=W, word_bits=E, network=network)
    args = (rows[:, :T_], rows[:, T_:]) if T_ < N else (rows,)
    got = evaluate_words(t, _word(sw)[:, None], *args)
    assert np.array_equal(got.reshape(n, K, W), R.gather_rows(sw, *args, size=N, k=K, network=network))


def test_settings_gates_are_the_reference():
    N, K = 9, 4
    masks = RNG.integers(0, 2, size=(32, N))
    got = evaluate_words(bind(G.GatherSettings, size=N, k=K), _word(masks)[:, None])
    assert np.array_equal(got.reshape(-1), _word(R.gather_settings(masks, K)))


@pytest.mark.parametrize("module,key,target", [
    ("boolean_dsa_topk_mask", "DsaButterflyRowsPad_v2{T=9,N=16,K=8,W=4,E=8}",
     lambda: bind(G.GatherRows, rows=9, size=16, k=8, width=4, word_bits=8, network="butterfly")),
    ("boolean_dsa_topk", "DsaWaksmanRows_v2{N=9,K=8,W=3,E=16}",
     lambda: bind(G.GatherRows, rows=9, size=9, k=8, width=3, word_bits=16, network="waksman")),
    ("boolean_dsa_topk_mask", "DsaButterflySettings_v2{N=33,K=8}", lambda: bind(G.GatherSettings, size=33, k=8)),
])
def test_lowering_is_the_replaced_definitions(module, key, target):
    got = L.lower(target())
    assert (got.ands, got.type) == (_pin(module, key)["and"], _pin(module, key)["type"]), key


def test_launch():
    assert G.launch(5000, 2048, 576, 8) == (dict(size=6144, k=2048), dict(rows=5000, size=6144, k=2048, width=576, word_bits=8, network="butterfly"))


@pytest.mark.parametrize("format,rows", [("bf16", 7), ("bf16", 1030), ("f32", 5), ("e4m3", 3), ("i32", 6)])
def test_gather_lowers_as_the_replaced_gathers(format, rows):
    from op_circuits.registry import boolean_fp8_moe as BF
    from op_circuits.registry import boolean_gather as BGA

    old = {"bf16": BGA.gather_bf16, "f32": BGA.gather_f32, "e4m3": BF.gather_e4m3, "i32": BGA.gather_i32}[format](rows)
    a, b = L.lower(old), L.lower(bind(G.Gather, rows=rows, format=format))
    assert (a.ands, a.type) == (b.ands, b.type)
