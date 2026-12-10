"""`token_select_nan_first` against ATen's argmax rule written here (the first NaN if any, else the first maximum, +0 = -0), which a
B300's `torch.argmax` matched on every row of the capture `glm53_v1_greedy_capture` cites: edge words, rows tied across every chunk
boundary, NaNs before and after the maximum and at logits[0], all -inf; at GLM-5.3's vocabulary through the combine, its chunk
partials the chunk Definition's where a row's ties and NaNs sit; and `TokenSelect_v4`'s token on every row without a NaN."""
from __future__ import annotations

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation import evaluate

from verity_vllm.definitions.registry import b1
from verity_vllm.definitions.registry import dead_free as DF
from verity_vllm.definitions.registry import token_select_nan_first as N

RNG = np.random.default_rng(20261209)
#: ±0, ±inf, quiet and signalling NaNs of both signs, the largest finite, the least subnormal, ±1
EDGES = [0x0000, 0x8000, 0x7F80, 0xFF80, 0x7FC0, 0xFFC1, 0x7F81, 0xFF81, 0x7F7F, 0xFF7F, 0x0001, 0x8001, 0x3F80, 0xBF80]
NAN, ONE, NEG_ONE, NEG_INF = 0x7FC0, 0x3F80, 0xBF80, 0xFF80
GLM53_V = 154880


def rule(row: list[int]) -> int:
    w = np.asarray(row, dtype=np.uint32)
    nan = (w & 0x7FFF) > 0x7F80
    if nan.any():
        return int(np.argmax(nan))
    f = (w << 16).view(np.float32)
    return int(np.flatnonzero(f == f.max())[0])


def token(row: list[int]) -> int:
    return int(evaluate(bind(N.TokenSelectNanFirst, V=len(row)), row)[0])


def rows(V: int) -> list[list[int]]:
    """Constant rows of each edge word, edge words mixed, random words; ones tied at both ends of every chunk over -1s; and a NaN
    at logits[0], before the maximum, after it and at the last lane."""
    out = [[w] * V for w in EDGES]
    out += [[int(w) for w in RNG.choice(EDGES, V)] for _ in range(8)]
    out += [[int(w) for w in RNG.integers(0, 1 << 16, V)] for _ in range(4)]
    for lo, hi in b1.chunks(V, min(DF.CHUNK, V)):
        out.append([ONE if j in (lo, hi - 1) else NEG_ONE for j in range(V)])
    for at in sorted({0, 1, V // 2, V - 1}):
        out.append([NAN if j == at else (ONE if j == V // 3 else NEG_ONE) for j in range(V)])
    out.append([0x8000 if j % 2 else 0x0000 for j in range(V)])
    return out


@pytest.mark.parametrize("V", [1, 2, 3, 64, 65, 200])
def test_the_select_is_atens_argmax(V: int) -> None:
    for row in rows(V):
        assert token(row) == rule(row), row


def test_the_bf16_nan_test_takes_every_nan_and_nothing_else() -> None:
    words = [*EDGES, *RNG.integers(0, 1 << 16, 256).tolist()]
    for w in words:
        assert evaluate(N.Bf16IsNan, int(w))[0] == int((w & 0x7FFF) > 0x7F80), hex(w)


@pytest.mark.parametrize("V", [3, 65, 200])
def test_without_a_nan_it_is_token_select_v4_and_with_one_it_is_not_where_logits_0_is_finite(V: int) -> None:
    v4 = bind(DF.TokenSelectV4, V=V)
    for row in rows(V):
        has_nan = any((w & 0x7FFF) > 0x7F80 for w in row)
        if not has_nan:
            assert token(row) == int(evaluate(v4, row)[0]), row
        elif (row[0] & 0x7FFF) <= 0x7F80 and rule(row) != rule([NEG_INF if (w & 0x7FFF) > 0x7F80 else w for w in row]):
            assert token(row) != int(evaluate(v4, row)[0]), row


def _partial(chunk: list[int]) -> tuple[int, int, int]:
    """A chunk's (best, index, NaN held) by the rule: its first NaN, else its first maximum above -inf, else (-inf, 0)."""
    w = np.asarray(chunk, dtype=np.uint32)
    nan = (w & 0x7FFF) > 0x7F80
    if nan.any():
        i = int(np.argmax(nan))
        return int(w[i]), i, 1
    f = (w << 16).view(np.float32)
    if (f == -np.inf).all():
        return NEG_INF, 0, 0
    i = int(np.flatnonzero(f == f.max())[0])
    return int(w[i]), i, 0


def _glm53_token(row: list[int], special: set[int]) -> int:
    """``row``'s token at V = 154,880: chunk c's partial the chunk Definition's when c is in ``special``, else the rule's, and the
    combine Definition over them."""
    best, idx, nan = [], [], []
    for c, (lo, hi) in enumerate(b1.chunks(GLM53_V, DF.CHUNK)):
        if c in special:
            out = evaluate(bind(N.TokenSelectNanFirstChunk, C=hi - lo), row[lo:hi])
            p = (int(out[0]), int(out[1]), int(out[2]))
            assert p == _partial(row[lo:hi]), (c, p)
        else:
            p = _partial(row[lo:hi])
        best.append(p[0])
        idx.append(p[1])
        nan.append(p[2])
    return int(evaluate(bind(N.TokenSelectNanFirstCombine, V=GLM53_V, C=DF.CHUNK), row[0], best, idx, nan)[0])


def test_at_glm53s_vocabulary_ties_and_nans_across_chunks_and_shards_are_atens_argmax() -> None:
    """Ties at both sides of a chunk boundary, of a tensor-parallel shard's (19,360 logits a rank) and of the row's ends; a NaN
    behind a maximum, ahead of it, at logits[0], in the last chunk and two NaNs in different chunks."""
    shard = GLM53_V // 8
    cases = [({shard - 1, shard}, set()), ({0, GLM53_V - 1}, set()), ({DF.CHUNK * 7 + 63, DF.CHUNK * 8}, set()),
             ({1000}, {2000}), ({5000}, {100}), ({77}, {0}), ({3}, {GLM53_V - 1}), (set(), {shard * 3 + 5, shard * 5}),
             ({shard * 2, shard * 6}, {shard * 7, shard * 4 + 1})]
    for ones, nans in cases:
        base = RNG.integers(0x8000, 0xBF80, GLM53_V).astype(np.uint16)
        for j in ones:
            base[j] = ONE
        for j in nans:
            base[j] = NAN
        row = [int(w) for w in base]
        special = {j // DF.CHUNK for j in ones | nans} | {0}
        assert _glm53_token(row, special) == rule(row), (ones, nans)
