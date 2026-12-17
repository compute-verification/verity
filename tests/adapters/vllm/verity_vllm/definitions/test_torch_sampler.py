"""`registry.torch_sampler`, `rejection_sampler` and `torch_sampler_words`: each Definition computes, word for word, its numpy twin (`numerics.torch_sampler_twins`)
on random words and on the special ones (NaN, ±inf, ±0, a row of -inf); the twins themselves are held to torch's CUDA
kernels only on a GPU, which no test here runs."""
from __future__ import annotations

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation.bits import evaluate_lowered, evaluate_words

from verity_vllm.definitions.numerics import torch_kernels as TK
from verity_vllm.definitions.numerics import torch_sampler_twins as N
from verity_vllm.definitions.registry import rejection_sampler as RS
from verity_vllm.definitions.registry import torch_sampler as TS
from verity_vllm.definitions.registry import torch_sampler_words as TW

F32_SPECIALS = np.array([0, 0x80000000, 1, 0x80000001, 0x007FFFFF, 0x7F7FFFFF, 0xFF7FFFFF, 0x7F800000, 0xFF800000, 0x7FC00000,
                         0xFFC00001, 0x3F800000, 0xBF800000], np.uint32)


def _f32(a) -> np.ndarray:
    return np.asarray(a, np.float32).view(np.uint32)


def _same(got, want) -> None:
    got, want = np.asarray(got, np.uint64), np.asarray(want, np.uint64)
    assert got.shape == want.shape and (got == want).all(), np.argwhere(got != want)[:5]


def _ev(d, *args) -> np.ndarray:
    return np.asarray(evaluate_words(d, *args))


def _ew(d, *args) -> np.ndarray:
    return np.asarray(evaluate_lowered(d, *args))


def rows(rng, V: int) -> np.ndarray:
    """Two normal rows, then one with a NaN, one with +inf, one of -inf, one of ±0 and one of the specials at random."""
    x = _f32(rng.normal(0, 3, (7, V)))
    x[2, 77] = 0x7FC00000
    x[3, V // 2] = 0x7F800000
    x[4] = 0xFF800000
    x[5] = rng.choice(np.array([0, 0x80000000], np.uint32), V)
    x[6] = rng.choice(F32_SPECIALS, V)
    return x


def test_the_threads_order_covers_the_row_once() -> None:
    for V in (12256, 12288, 13312, 154880):
        order = N.ilp_order(V)
        assert sorted(order[order >= 0]) == list(range(V))
        assert sum(n for _, n, _ in TS.softmax_groups(V)) == TS.THREADS
        assert sum(n * (4 * (V // TS.SPAN) + t) for _, n, t in TS.softmax_groups(V)) == V
    assert TS.softmax_groups(154880) == [(0, 256, 4), (256, 768, 3)]


def test_a_lanes_max_and_sum_fold_its_elements_in_order() -> None:
    rng = np.random.default_rng(1)
    x, t = _f32(rng.normal(0, 3, (8, 2, 4))), _f32(rng.normal(0, 3, (8, 3)))
    x[1, 0, 1], x[2, 1, 2], t[5, 1] = 0x7FC00000, 0x7F800000, 0x80000000
    x[3], t[3] = 0xFF800000, 0xFF800000
    x[4], t[4] = rng.choice(F32_SPECIALS, (2, 4)), rng.choice(F32_SPECIALS, 3)
    mx = _f32(rng.normal(0, 3, 8))
    mx[3] = N.LOWEST

    def fold(el):
        m, s = np.full(8, N.LOWEST, np.uint32), np.zeros(8, np.uint32)
        for j in range(el.shape[1]):
            m, s = TK.fmaxf(m, el[:, j]), TK.add(s, N.expf(TK.add(el[:, j], TK.neg(mx))))
        return m, s

    m, s = fold(np.concatenate([x.reshape(8, -1), t], 1))
    _same(_ev(bind(TS.SoftmaxF32LaneMax, KL=2, T=3), x, t).reshape(-1), m)
    _same(_ev(bind(TS.SoftmaxF32LaneSum, KL=2, T=3), x, t, mx).reshape(-1), s)
    m, s = fold(x.reshape(8, -1))
    _same(_ev(bind(TS.SoftmaxF32LaneMax, KL=2, T=0), x).reshape(-1), m)
    _same(_ev(bind(TS.SoftmaxF32LaneSum, KL=2, T=0), x, mx).reshape(-1), s)


def test_an_output_is_the_epilogue() -> None:
    rng = np.random.default_rng(2)
    x = np.concatenate([_f32(rng.normal(0, 3, 32)), F32_SPECIALS])
    mx = np.concatenate([_f32(rng.normal(0, 3, 32)), rng.choice(F32_SPECIALS, len(F32_SPECIALS))])
    s = np.concatenate([_f32(rng.uniform(0, 400, 32)), rng.choice(F32_SPECIALS, len(F32_SPECIALS))])
    want = TK.div(N.expf(TK.add(x, TK.neg(mx))), s)
    _same(_ev(TS.SoftmaxF32Out, x, mx, s).reshape(-1), want)


@pytest.mark.slow
@pytest.mark.parametrize("V", [12256, 13312])
def test_a_row_is_torch_softmax(V: int) -> None:
    """A whole row at the least V the block kernel runs at (two groups of threads by their tail) and at one group, about
    15 s each: a row's thread order and trees are what nothing smaller reaches."""
    x = rows(np.random.default_rng(V), V)
    _same(_ev(bind(TS.SoftmaxF32Row, V=V), x).reshape(x.shape), N.softmax_rows(x))


#: Random123's known answers for Philox4x32-10: (counter, key, output)
PHILOX_KAT = [((0, 0, 0, 0), (0, 0), (0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8)),
              ((0xFFFFFFFF,) * 4, (0xFFFFFFFF,) * 2, (0x408F276D, 0x41C83B0E, 0xA20BC7C6, 0x6D5451FD)),
              ((0x243F6A88, 0x85A308D3, 0x13198A2E, 0x03707344), (0xA4093822, 0x299F31D0),
               (0xD16CFE09, 0x94FDCCEB, 0x5001E420, 0x24126EA1))]
#: curand words at the edges of the distributions: 0 (u = 2^-33), the largest (u = 1), those whose u is 1 - 2^-24 or crosses
#: it, 0.5 (lg2's one word where v(0) shows) and its neighbours
CURAND_EDGES = np.array([0, 1, 2, 0x7FFFFFFF, 0x80000000, 0x7FFFFF80, 0x40000000, 0xFFFFFE7F, 0xFFFFFE80, 0xFFFFFF7F, 0xFFFFFF80,
                         0xFFFFFFFE, 0xFFFFFFFF], np.uint64)


def test_philox_is_random123s() -> None:
    for c, k, want in PHILOX_KAT:
        assert tuple(int(w) for w in N.philox4x32_10(*c, *k)) == want
    seed = np.array([k[0] | k[1] << 32 for _, k, _ in PHILOX_KAT], np.uint64)
    keys = _ev(TS.CurandPhiloxKeys, seed).reshape(len(seed), -1)
    for row, (c, _, want) in zip(keys, PHILOX_KAT):
        ctr, idx = np.array([c[0] | c[1] << 32], np.uint64), np.array([c[2]], np.uint64)
        if c[3] == 0:
            assert tuple(int(w) for w in _ev(bind(TS.CurandPhilox, W=4), ctr, idx, row[None]).reshape(-1)) == want


@pytest.mark.slow
def test_a_philox_call_is_the_twins() -> None:
    """Every width on random counters, indices and seeds, about 15 s of tracing: the rows reach only the widths their shapes
    have."""
    rng = np.random.default_rng(5)
    seed, ctr = (rng.integers(0, 1 << 63, 16, dtype=np.uint64) * np.uint64(2) + np.uint64(1) for _ in range(2))
    idx = rng.integers(0, 1 << 32, 16, dtype=np.uint64)
    keys = _ev(TS.CurandPhiloxKeys, seed).reshape(16, -1)
    want = np.array([N.philox4x32_10(c & 0xFFFFFFFF, c >> 32, i, 0, s & 0xFFFFFFFF, s >> 32)
                     for c, i, s in zip(ctr.tolist(), idx.tolist(), seed.tolist())], np.uint64)
    for w in range(1, 5):
        _same(_ev(bind(TS.CurandPhilox, W=w), ctr, idx, keys).reshape(16, w), want[:, :w])


def test_a_curand_words_uniform_rand_and_exponential() -> None:
    w = np.concatenate([np.random.default_rng(6).integers(0, 1 << 32, 2000, dtype=np.uint64), CURAND_EDGES])
    u = N.curand_uniform(w)
    assert {0x2F000000, 0x3F000000, 0x3F7FFFFF, 0x3F800000} <= set(u.tolist())
    _same(_ev(TS.CurandUniform, w).reshape(-1), u)
    _same(_ev(TS.CurandRand, w).reshape(-1), N.rand_words(w))
    _same(_ev(TS.CurandExponential, w).reshape(-1), N.exponential_words(w))


def test_each_element_has_one_curand_word() -> None:
    for n, sms, tps in ((600, 1, 256), (1100, 1, 256), (300, 4, 512), (154880, 132, 2048), (5000, 3, 1536)):
        T, step = TS.curand_launch(n, sms, tps)
        groups = TS.curand_groups(n, sms, tps)
        assert len(groups) == step // 4 and all(sum(c for c, _ in call) <= T for call in groups)
        assert sum(c * w for call in groups for c, w in call) == n


#: (N, SMS, TPS): one block of 256 threads with 3 elements below thread 88 and 2 above, a second call of curand_uniform4, and
#: the grid at ceil(N / 256) blocks
CURAND_SHAPES = [(600, 1, 256), (1100, 1, 256), (300, 4, 512)]
#: (seed, offset): small, a counter that carries into its high word at the second call, and the largest
CURAND_STATES = [(42, 8), ((1 << 40) + 5, 4 * 0xFFFFFFFF), ((1 << 64) - 1, (1 << 64) - 4)]


@pytest.mark.parametrize("n,sms,tps", CURAND_SHAPES)
def test_the_curand_rows_are_torchs(n: int, sms: int, tps: int) -> None:
    seed, offset = (np.array([s[i] for s in CURAND_STATES], np.uint64) for i in (0, 1))
    rand = _ev(bind(TS.CurandRandRow, N=n, SMS=sms, TPS=tps), seed, offset).reshape(len(seed), n)
    exp = _ev(bind(TS.CurandExponentialRow, N=n, SMS=sms, TPS=tps), seed, offset).reshape(len(seed), n)
    after = _ev(bind(TS.CurandOffsetAfter, N=n, SMS=sms, TPS=tps), offset).reshape(-1)
    for i, (s, o) in enumerate(CURAND_STATES):
        _same(rand[i], N.uniform_rows(s, o, n, sms, tps))
        _same(exp[i], N.exponential_rows(s, o, n, sms, tps))
        assert int(after[i]) == N.offset_after(o, n, sms, tps) % (1 << 64)


def test_a_double_is_curands_from_its_two_words() -> None:
    rng = np.random.default_rng(7)
    edge = np.array([0, 1, 0x1FFFFF, 0x200000, 0xFFFFFFFF, 0x80000000], np.uint64)
    x = np.concatenate([rng.integers(0, 1 << 32, 500, dtype=np.uint64), np.repeat(edge, len(edge))])
    y = np.concatenate([rng.integers(0, 1 << 32, 500, dtype=np.uint64), np.tile(edge, len(edge))])
    want = N.uniform_double_words(x, y)
    assert 0 in set(want.tolist()) and (want.view(np.float64) < 1).all()
    _same(_ev(TS.CurandUniformDouble, x, y).reshape(-1), want)


def test_each_double_has_one_call_component() -> None:
    for n, sms, tps in ((600, 1, 256), (1100, 1, 256), (300, 4, 512), (154880, 132, 2048)):
        T, step = TS.curand_launch(n, sms, tps, TS.DOUBLE)
        groups = TS.curand_groups(n, sms, tps, TS.DOUBLE)
        assert len(groups) == step // 4 and sum(c * w for call in groups for c, w in call) == n
        assert N.offset_after_double(0, n, sms, tps) == step


@pytest.mark.parametrize("n,sms,tps", CURAND_SHAPES)
def test_the_double_rows_are_torchs(n: int, sms: int, tps: int) -> None:
    seed, offset = (np.array([s[i] for s in CURAND_STATES], np.uint64) for i in (0, 1))
    got = _ev(bind(TS.CurandUniformDoubleRow, N=n, SMS=sms, TPS=tps), seed, offset).reshape(len(seed), n)
    after = _ev(bind(TS.CurandOffsetAfterDouble, N=n, SMS=sms, TPS=tps), offset).reshape(-1)
    for i, (s, o) in enumerate(CURAND_STATES):
        _same(got[i], N.uniform_double_rows(s, o, n, sms, tps))
        assert int(after[i]) == N.offset_after_double(o, n, sms, tps) % (1 << 64)


def rejection_rows(rng, R: int, V: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """R rows of probabilities with zeros and repeated values, a NaN-free 1 / q for each, and drafts in and out of 0..V-1."""
    p = TK.bf16(_f32(rng.dirichlet(np.ones(V), R))).astype(np.uint32) << 16
    p[rng.random(p.shape) < 0.2] = 0
    iq = _f32(1 / rng.exponential(1, (R, V)))
    d = rng.integers(0, V, R)
    d[: 3] = [-1, V, V - 1][: R]
    return p, iq, d


@pytest.mark.parametrize("V", [7, 64, 200])
def test_a_recovered_token_is_the_kernels(V: int) -> None:
    rng = np.random.default_rng(V)
    p, iq, d = rejection_rows(rng, 6, V)
    p[3] = 0
    _same(_ev(bind(RS.RecoveredToken, V=V), p, iq, d.astype(np.uint32)).reshape(-1), N.recovered_tokens(p, iq, d))


@pytest.mark.parametrize("V", [7, 64, 200])
def test_a_word_at_an_index_is_the_rows(V: int) -> None:
    rng = np.random.default_rng(V + 1)
    x = _f32(rng.normal(0, 1, (5, V)))
    d = np.array([0, V - 1, V // 2, -1, V])
    want = np.where((d >= 0) & (d < V), x[np.arange(5), np.clip(d, 0, V - 1)], 0)
    _same(_ev(bind(RS.F32AtIndex, V=V), x, d.astype(np.uint32)).reshape(-1), want)


def test_a_requests_drafts_are_accepted_as_the_kernel_does() -> None:
    """K = 3 drafts over rows of 200: all taken, each one the first rejected, a padded draft, a NaN probability, u at the
    probability itself and just above it, and u = +0."""
    K, V = 3, 200
    rng = np.random.default_rng(11)
    cases = []
    for c in range(12):
        p, _, _ = rejection_rows(rng, K, V)
        d = rng.integers(0, V, K)
        pd = TK.as_f32(p[np.arange(K), d]).astype(np.float64)
        u = rng.uniform(0, 1, K) * pd if c % 3 == 0 else rng.uniform(0, 1, K)
        if c == 1:
            u = pd.copy()
        if c == 2:
            u = np.nextafter(pd, 2.0)
        if c == 4:
            d[1] = -1
        if c == 5:
            p[0, d[0]] = 0x7FC00000
        if c == 6:
            u[:] = 0.0
        cases.append((p, u.view(np.uint64), d, rng.integers(0, V, K), int(rng.integers(0, V))))
    x, u, d, rec, bonus = (np.stack([c[i] for c in cases]) for i in range(5))
    got = _ev(bind(RS.RejectionRandomSample, K=K, V=V), x, u, d.astype(np.uint32), rec.astype(np.uint32), bonus.astype(np.uint32))
    want = np.stack([N.accept_random(*c) for c in cases]).astype(np.int32).view(np.uint32)
    _same(got.reshape(len(cases), K + 1), want)
    assert {int((w != 0xFFFFFFFF).sum()) for w in want} >= {1, K + 1}


def argmax_rows(rng, V: int) -> np.ndarray:
    """`rows`, then rows of NaN, of ties of +inf and of bf16-rounded values (so maxima repeat), and two NaNs late in a row."""
    x = np.concatenate([rows(rng, max(V, 78))[:, :V], np.zeros((4, V), np.uint32)])
    x[7] = 0xFFC00001
    x[8] = rng.choice(np.array([0x7F800000, 0xFF800000, 0x3F800000], np.uint32), V)
    x[9] = TK.bf16(_f32(rng.normal(0, 1, V))).astype(np.uint32) << 16
    x[10] = _f32(rng.normal(0, 3, V))
    x[10, [V // 2, V - 1]] = [0xFFC00001, 0x7FC00000]
    return x


@pytest.mark.parametrize("V", [1, 7, 64, 200, 4100])
def test_argmax_is_torchs(V: int) -> None:
    rng = np.random.default_rng(V)
    x = argmax_rows(rng, V)
    _same(_ev(bind(TS.F32ArgmaxNanFirst, V=V), x).reshape(-1), N.argmax_rows(x))
    p = _f32(rng.uniform(0, 1, x.shape))
    p[0, 0], p[1, 0] = 0, 0x7FC00000
    _same(_ev(bind(TS.F32DivArgmax, V=V), p, x).reshape(-1), N.argmax_rows(TK.div(p, x)))


def test_the_word_definitions_are_their_twins() -> None:
    """The word views compute what their Boolean Definitions' twins do: the curand rows and offset at one launch, the argmax,
    and the three row divisions, F32Div_v2 on each element."""
    n, sms, tps = CURAND_SHAPES[1]
    seed, offset = (np.array([s[i] for s in CURAND_STATES], np.uint64) for i in (0, 1))
    exp = _ew(bind(TW.CurandExponentialRowWords, N=n, SMS=sms, TPS=tps), seed, offset).reshape(len(seed), n)
    after = _ew(bind(TW.CurandOffsetAfterWords, N=n, SMS=sms, TPS=tps), offset).reshape(-1)
    for i, (s, o) in enumerate(CURAND_STATES):
        _same(exp[i], N.exponential_rows(s, o, n, sms, tps))
        assert int(after[i]) == N.offset_after(o, n, sms, tps) % (1 << 64)
    V = 200
    rng = np.random.default_rng(V)
    x = argmax_rows(rng, V)
    _same(_ew(bind(TW.F32ArgmaxNanFirstWords, V=V), x).reshape(-1), N.argmax_rows(x))
    p = _f32(rng.uniform(0, 1, x.shape))
    p[0, 0], p[1, 0] = 0, 0x7FC00000
    t = rng.choice(np.concatenate([_f32(rng.uniform(0.1, 2, 8)), F32_SPECIALS]), len(x))
    _same(_ew(bind(TW.F32RowDiv, V=V), p, x).reshape(x.shape), TK.div(p, x))
    _same(_ew(bind(TW.F32RowDivBy, V=V), x, t).reshape(x.shape), TK.div(x, t[:, None]))
    _same(_ew(bind(TW.F32RowReciprocal, V=V), x).reshape(x.shape), TK.div(np.full_like(x, 0x3F800000), x))


def test_the_rejection_word_definitions_are_their_twins() -> None:
    """The word views of the float64 uniform row and its offset at one launch, a recovered token and a request's acceptance."""
    n, sms, tps = CURAND_SHAPES[1]
    seed, offset = (np.array([s[i] for s in CURAND_STATES], np.uint64) for i in (0, 1))
    got = _ew(bind(TW.CurandUniformDoubleRowWords, N=n, SMS=sms, TPS=tps), seed, offset).reshape(len(seed), n)
    after = _ew(bind(TW.CurandOffsetAfterDoubleWords, N=n, SMS=sms, TPS=tps), offset).reshape(-1)
    for i, (s, o) in enumerate(CURAND_STATES):
        _same(got[i], N.uniform_double_rows(s, o, n, sms, tps))
        assert int(after[i]) == N.offset_after_double(o, n, sms, tps) % (1 << 64)
    V, K = 200, 2
    rng = np.random.default_rng(12)
    p, iq, d = rejection_rows(rng, 4, V)
    _same(_ew(bind(TW.RecoveredTokenWords, V=V), p, iq, d.astype(np.uint32)).reshape(-1), N.recovered_tokens(p, iq, d))
    x, dd = p[:K][None], np.array([[3, 5]])
    u = np.array([[0.0, 1.0]]).view(np.uint64)
    rec, bonus = np.array([[7, 9]]), np.array([11])
    want = N.accept_random(x[0], u[0], dd[0], rec[0], 11).astype(np.int32).view(np.uint32)
    _same(_ew(bind(TW.RejectionRandomSampleWords, K=K, V=V), x, u, dd.astype(np.uint32), rec.astype(np.uint32),
              bonus.astype(np.uint32)).reshape(-1), want)


@pytest.mark.slow
def test_a_word_row_is_torch_softmax() -> None:
    """The softmax's word view at the least V, about 15 s: the wiring of V words both ways around the row."""
    x = rows(np.random.default_rng(3), TS.V_MIN)[:2]
    _same(_ew(bind(TW.SoftmaxF32RowWords, V=TS.V_MIN), x).reshape(x.shape), N.softmax_rows(x))


def test_the_argmax_twin_is_cpu_torchs() -> None:
    torch = pytest.importorskip("torch")
    x = argmax_rows(np.random.default_rng(0), 300)
    _same(N.argmax_rows(x), torch.from_numpy(x.view(np.float32)).argmax(-1).numpy())


@pytest.mark.parametrize("d,statics", [
    (TS.SoftmaxF32Row, {"V": 12252}), (TS.SoftmaxF32Row, {"V": 12258}), (TS.SoftmaxF32Rows, {"R": 0, "V": 12256}),
    (TS.SoftmaxF32Rows, {"R": 2, "V": 4096}), (TS.SoftmaxF32LaneMax, {"KL": 0, "T": 1}), (TS.SoftmaxF32LaneSum, {"KL": 2, "T": 5}),
    (TS.CurandRandRow, {"N": 0, "SMS": 1, "TPS": 256}), (TS.CurandExponentialRow, {"N": 1 << 31, "SMS": 1, "TPS": 256}),
    (TS.CurandRandRow, {"N": 8, "SMS": 1, "TPS": 128}), (TS.CurandOffsetAfter, {"N": 8, "SMS": 0, "TPS": 256}),
    (TS.CurandPhilox, {"W": 5}), (TS.CurandCounters, {"K": 0}), (TS.F32ArgmaxNanFirst, {"V": 0}),
    (TS.F32DivArgmax, {"V": (1 << 30) + 1}), (TW.SoftmaxF32RowWords, {"V": 12258}), (TW.F32RowDiv, {"V": 0}),
    (TW.CurandExponentialRowWords, {"N": 0, "SMS": 1, "TPS": 256}), (TW.F32ArgmaxNanFirstWords, {"V": 0}),
    (TS.CurandUniformDoubleRow, {"N": 0, "SMS": 1, "TPS": 256}), (TS.CurandOffsetAfterDouble, {"N": 8, "SMS": 1, "TPS": 128}),
    (RS.RecoveredToken, {"V": 0}), (RS.F32AtIndex, {"V": (1 << 30) + 1}), (RS.RejectionRandomSample, {"K": 0, "V": 8}),
    (RS.RejectionRandomLoop, {"K": 0}), (RS.XorWords, {"N": 0}),
], ids=lambda a: getattr(a, "name", repr(a)))
def test_bind_refuses_statics_outside_the_kernels_range(d, statics) -> None:
    with pytest.raises(ValueError, match="refuses this binding"):
        bind(d, **statics)


def test_the_mixed_steps_selects_are_torchs_where() -> None:
    """`torch.where(temperature < eps, 1, T)` and `torch.where(temperature < eps, greedy, random)` of a step that samples some
    requests, the greedy bit each row's: on every special temperature and on token ids across the int64 range."""
    t = np.concatenate([F32_SPECIALS, _f32([0.7, 1e-5, 2.0])]).astype(np.uint64)
    for c in (0, 1):
        got = _ew(bind(TW.TemperatureOrOne), np.full_like(t, c), t).reshape(-1)
        _same(got, np.full_like(t, 0x3F800000) if c else t)
    a = np.array([0, 5, (1 << 63) - 1, 1 << 63, (1 << 64) - 1], np.uint64)
    b = a[::-1].copy()
    for c in (0, 1):
        _same(_ew(bind(TW.TokenWhere), np.full_like(a, c), a, b).reshape(-1), a if c else b)
