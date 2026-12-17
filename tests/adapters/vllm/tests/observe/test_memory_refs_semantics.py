"""Element-by-element oracle for the memory model: for random small shapes / strides / offsets,
`read(view)[j]` equals the ref most recently written to the storage element logical position `j` maps to.

The oracle is a plain dict `storage element -> ref` (single dtype) or `storage byte -> (write, element, byte
in element, width, ref)` (mixed widths); it knows nothing about intervals, runs or refs compaction, so it
checks the whole chain `element_runs` -> interval splitting -> slicing -> `compact_refs` on the read side.
"""

from __future__ import annotations

import itertools
import random

import pytest
from verity.circuits.refs import Affine, Explicit, Grid, Refs, Strided, refs_from_json

from verity_vllm.observe.events import DTYPE_BYTES, StorageAlloc, ViewDesc
from verity_vllm.observe.fold import memory
from verity_vllm.observe.fold.memory import MemoryModel, Unresolved
from verity_vllm.observe.fold.views import row_view

DEV = "cuda:0"


def logical_elems(v: ViewDesc) -> list[int]:
    return [v.offset + sum(i * s for i, s in zip(idx, v.strides))
            for idx in itertools.product(*(range(n) for n in v.shape))]


def rand_view(rng: random.Random, alloc: int, n_elems: int, dtype: str, shape=None) -> ViewDesc:
    for _ in range(1000):
        if shape is None:
            rank = rng.randrange(0, 4)
            sh = tuple(rng.randrange(1, 5) for _ in range(rank))
        else:
            sh = shape
        strides = tuple(rng.choice([0, 1, 1, 1, 2, 3, 4, 7]) for _ in sh)
        span = sum((n - 1) * s for n, s in zip(sh, strides))
        if span < n_elems:
            return ViewDesc(alloc, rng.randrange(0, n_elems - span), sh, strides, dtype, DEV)
    raise RuntimeError("no view fits")


def rand_refs(rng: random.Random, k: int, count: int) -> Refs:
    c = rng.randrange(3)
    if c == 0:
        return Affine("n", k, rng.randrange(0, 50), count)
    if c == 1:
        return Explicit(tuple(("p", rng.randrange(3), rng.randrange(40)) for _ in range(count)))
    inner = rng.randrange(1, 4)
    return Strided("n", k, rng.randrange(10), inner, rng.randrange(0, 6), rng.choice([0, 1, 2]), count)


def check_read(m: MemoryModel, v: ViewDesc, expected: list) -> None:
    """`expected[j]` is the oracle ref of logical element j or None when unresolvable."""
    missing = [e for e, r in zip(logical_elems(v), expected) if r is None]
    if not missing:
        got = m.read(v)
        assert got.count == v.numel
        assert list(got) == expected
        assert [got[j] for j in range(got.count)] == expected           # random access agrees with iteration
        assert list(m.read(v)) == expected                              # reads do not mutate
        assert m.coverage(v) == 1.0
        return
    with pytest.raises(Unresolved) as ei:
        m.read(v)
    runs = ei.value.missing
    reported = [e for s, c in runs for e in range(s, s + c)]
    assert set(reported) == set(missing), (runs, missing)
    assert runs[0][0] == missing[0]                                     # logical order
    assert all(c > 0 for _, c in runs)
    assert m.coverage(v) == pytest.approx(1 - len(missing) / v.numel)


def test_single_dtype_random_program_matches_oracle():
    rng = random.Random(12345)
    N = 40
    for trial in range(60):
        dtype = rng.choice(["bfloat16", "float32", "int64"])
        m = MemoryModel()
        m.alloc(StorageAlloc(1, 0x1000, N * DTYPE_BYTES[dtype], DEV, 0, "op"))
        m.alloc(StorageAlloc(2, 0x2000, N * DTYPE_BYTES[dtype], DEV, 0, "op"))
        storage: dict[tuple[int, int], tuple] = {}                     # (alloc, elem) -> ref
        k = 0
        for _ in range(40):
            op = rng.random()
            alloc = rng.choice([1, 2])
            if op < 0.45:
                v = rand_view(rng, alloc, N, dtype)
                k += 1
                refs = rand_refs(rng, k, v.numel)
                m.write(v, refs)
                for j, e in enumerate(logical_elems(v)):
                    storage[(alloc, e)] = refs[j]
            elif op < 0.85:
                v = rand_view(rng, alloc, N, dtype)
                check_read(m, v, [storage.get((alloc, e)) for e in logical_elems(v)])
            else:
                src = rand_view(rng, alloc, N, dtype)
                dalloc = rng.choice([1, 2])
                dst = rand_view(rng, dalloc, N, dtype, shape=src.shape)
                exp = [storage.get((alloc, e)) for e in logical_elems(src)]
                held = [r for r in exp if r is not None]
                if len(held) != len(exp):
                    with pytest.raises(Unresolved):
                        m.move(src, dst)
                    continue
                m.move(src, dst)
                for j, e in enumerate(logical_elems(dst)):
                    storage[(dalloc, e)] = held[j]
        # final sweep: every element and a few random views
        for alloc in (1, 2):
            full = ViewDesc(alloc, 0, (N,), (1,), dtype, DEV)
            check_read(m, full, [storage.get((alloc, e)) for e in range(N)])
            for _ in range(5):
                v = rand_view(rng, alloc, N, dtype)
                check_read(m, v, [storage.get((alloc, e)) for e in logical_elems(v)])


def test_read_rows_matches_per_row_reads():
    rng = random.Random(7)
    N = 64
    for _ in range(30):
        m = MemoryModel()
        m.alloc(StorageAlloc(1, 0x1000, N * 2, DEV, 0, "op"))
        storage: dict[int, tuple] = {}
        for k in range(rng.randrange(1, 6)):
            v = rand_view(rng, 1, N, "bfloat16")
            refs = Affine("n", k, 0, v.numel)
            m.write(v, refs)
            for j, e in enumerate(logical_elems(v)):
                storage[e] = refs[j]
        rows = rng.randrange(1, 5)
        v = rand_view(rng, 1, N, "bfloat16", shape=(rows,) + tuple(rng.randrange(1, 4) for _ in range(rng.randrange(0, 3))))
        idx = [rng.randrange(rows) for _ in range(rng.randrange(1, 6))]
        exp = [storage.get(e) for i in idx for e in logical_elems(row_view(v, i))]
        if any(r is None for r in exp):
            with pytest.raises(Unresolved):
                m.read_rows(v, idx)
        else:
            assert list(m.read_rows(v, idx)) == exp


def test_read_rows_cache_is_invalidated_by_overlapping_writes_frees_and_generations():
    """[FOLD-01] `read_rows` memoises gathered rows per allocation; the memo must be invisible: after any interleaving of
    writes (partial rows, whole rows, strided views cutting through rows), frees, re-allocations and generation changes,
    a repeated gather equals the per-row oracle exactly (and a gather over a stale-then-rewritten row sees the rewrite)."""
    rng = random.Random(2026)
    N = 96
    for trial in range(80):
        m = MemoryModel()
        gen = 0
        m.alloc(StorageAlloc(1, 0x1000, N * 2, DEV, gen, "op"))
        storage: dict[int, tuple] = {}
        rows = rng.randrange(2, 7)
        inner = tuple(rng.randrange(1, 4) for _ in range(rng.randrange(0, 3)))
        views = [rand_view(rng, 1, N, "bfloat16", shape=(rows,) + inner) for _ in range(rng.randrange(1, 3))]
        k = 0
        for _ in range(60):
            op = rng.random()
            if op < 0.35:                                   # write: random view (may cut through gathered rows)
                v = rand_view(rng, 1, N, "bfloat16")
                k += 1
                refs = rand_refs(rng, k, v.numel)
                m.write(v, refs)
                for j, e in enumerate(logical_elems(v)):
                    storage[e] = refs[j]
            elif op < 0.45:                                 # write exactly one gathered row
                v = rng.choice(views)
                i = rng.randrange(rows)
                rv = row_view(v, i)
                k += 1
                refs = rand_refs(rng, k, rv.numel)
                m.write(rv, refs)
                for j, e in enumerate(logical_elems(rv)):
                    storage[e] = refs[j]
            elif op < 0.50:                                 # free, then re-allocate (same or new generation)
                m.free(1)
                storage.clear()
                if rng.random() < 0.5:
                    gen += 1
                m.alloc(StorageAlloc(1, 0x1000, N * 2, DEV, gen, "op"))
            elif op < 0.53:                                 # regeneration without a free (implied by the adapter)
                gen += 1
                m.alloc(StorageAlloc(1, 0x1000, N * 2, DEV, gen, "op"))
                storage.clear()
            else:                                           # gather (repeated gathers hit the memo)
                v = rng.choice(views)
                idx = [rng.randrange(rows) for _ in range(rng.randrange(1, 8))]
                exp = [storage.get(e) for i in idx for e in logical_elems(row_view(v, i))]
                if any(r is None for r in exp):
                    with pytest.raises(Unresolved):
                        m.read_rows(v, idx)
                else:
                    assert list(m.read_rows(v, idx)) == exp
        st = m.stats()
        assert st.extra["row_cache_hits"] >= 0 and st.reads >= st.extra["row_cache_hits"]


def test_mixed_width_random_program_matches_byte_oracle():
    """Bytes are the truth: an element is resolvable iff all its bytes come from one write, of the same width,
    of the same written element, in the right byte order (so clobbered half-elements are unwritten)."""
    rng = random.Random(99)
    NB = 64                                                            # bytes per allocation
    dtypes = ["int8", "bfloat16", "int16", "int32", "float32", "int64"]
    for trial in range(60):
        m = MemoryModel()
        m.alloc(StorageAlloc(1, 0x1000, NB, DEV, 0, "op"))
        bytes_: dict[int, tuple] = {}                                  # byte -> (write id, elem j, byte in elem, width, ref)
        k = 0
        for _ in range(40):
            dtype = rng.choice(dtypes)
            w = DTYPE_BYTES[dtype]
            v = rand_view(rng, 1, NB // w, dtype)
            if rng.random() < 0.5:
                k += 1
                refs = rand_refs(rng, k, v.numel)
                m.write(v, refs)
                for j, e in enumerate(logical_elems(v)):
                    for b in range(w):
                        bytes_[e * w + b] = (k, j, b, w, refs[j])
            else:
                expected = []
                for e in logical_elems(v):
                    cells = [c for c in (bytes_.get(e * w + b) for b in range(w)) if c is not None]
                    ok = len(cells) == w and len({(c[0], c[1]) for c in cells}) == 1 \
                        and cells[0][3] == w and all(c[2] == b for b, c in enumerate(cells))
                    expected.append(cells[0][4] if ok else None)
                check_read(m, v, expected)
        # every dtype's full view at the end
        for dtype in dtypes:
            w = DTYPE_BYTES[dtype]
            v = ViewDesc(1, 0, (NB // w,), (1,), dtype, DEV)
            expected = []
            for e in range(NB // w):
                cells = [c for c in (bytes_.get(e * w + b) for b in range(w)) if c is not None]
                ok = len(cells) == w and len({(c[0], c[1]) for c in cells}) == 1 \
                    and cells[0][3] == w and all(c[2] == b for b, c in enumerate(cells))
                expected.append(cells[0][4] if ok else None)
            check_read(m, v, expected)


def test_generation_bump_and_free_in_random_program():
    rng = random.Random(3)
    N = 32
    m = MemoryModel()
    gen = 0
    m.alloc(StorageAlloc(1, 0x1000, N * 4, DEV, gen, "op"))
    storage: dict[int, tuple] = {}
    for step in range(200):
        r = rng.random()
        if r < 0.1:
            gen += 1
            m.alloc(StorageAlloc(1, 0x1000, N * 4, DEV, gen, "op"))
            storage.clear()
        elif r < 0.15:
            m.free(1)
            storage.clear()
            with pytest.raises(Unresolved) as ei:
                m.read(ViewDesc(1, 0, (N,), (1,), "float32", DEV))
            assert ei.value.reason == "freed"
            gen += 1
            m.alloc(StorageAlloc(1, 0x1000, N * 4, DEV, gen, "op"))
        elif r < 0.6:
            v = rand_view(rng, 1, N, "float32")
            refs = Affine("n", step, 0, v.numel)
            m.write(v, refs)
            for j, e in enumerate(logical_elems(v)):
                storage[e] = refs[j]
        else:
            v = rand_view(rng, 1, N, "float32")
            check_read(m, v, [storage.get(e) for e in logical_elems(v)])
    st = m.stats()
    assert st.allocations == 1 and st.live_allocations == 1 and st.intervals == len(m.intervals(1))


def test_a_gathered_read_carries_the_rows_it_reads_and_no_byte_between_them():
    """A gathered read carries what its rows read that nothing wrote: rows that follow one another as one run, a row a
    step wrote among them staying that step's. The bytes between the rows read are left, so a view of another width
    reads them as its own: a cache whose blocks hold their rows and then the rows' scales."""
    m = MemoryModel()
    issued = []

    def carried(run):
        issued.append((run.offset, run.numel, run.bits))
        return Affine("p", 7, 100 * len(issued), run.numel)

    m.carried = carried
    cache = ViewDesc(1, 0, (8, 4), (4, 1), "bfloat16", DEV)
    m.write(row_view(cache, 2), Affine("n", 3, 0, 4))
    assert list(m.read_rows(cache, [0, 1, 2, 3, 6])) == [("p", 7, 100 + i) for i in range(8)] + [("n", 3, i) for i in range(4)] + [
        ("p", 7, 200 + i) for i in range(4)] + [("p", 7, 300 + i) for i in range(4)]
    assert issued == [(0, 8, 16), (12, 4, 16), (24, 4, 16)]
    # rows 4 and 5 were not read: their bytes are four f32 words, which a view of them reads and carries at its width
    scales = ViewDesc(1, 8, (4,), (1,), "float32", DEV)
    assert list(m.read_rows(scales, [0, 1, 3])) == [("p", 7, 400), ("p", 7, 401), ("p", 7, 500)]
    assert issued[3:] == [(8, 2, 32), (11, 1, 32)]
    m.write(row_view(cache, 7), Affine("n", 4, 0, 4))
    assert list(m.read_rows(cache, [6, 7])) == [("p", 7, 300 + i) for i in range(4)] + [("n", 4, i) for i in range(4)]
    assert list(m.read(row_view(cache, 1))) == [("p", 7, 104 + i) for i in range(4)] and len(issued) == 5
    with pytest.raises(Unresolved, match="width"):
        m.read(row_view(cache, 4))
    m.free(1)
    with pytest.raises(Unresolved):
        m.read(row_view(cache, 1))


def test_a_view_of_many_leading_parts_reads_as_one_grid_of_the_same_sequence(monkeypatch):
    """A permuted view over one producer with more leading-axis parts than the bound is one `Grid`: every leaf the
    Concat of its parts held, in the same order, at a size its rank bounds."""
    rng = random.Random(31)
    monkeypatch.setattr(memory, "_MAX_GEOMETRY_PARTS", 3)
    grids = 0
    for _ in range(300):
        rank = rng.randrange(3, 7)
        shape = tuple(rng.randrange(2, 5) for _ in range(rank))
        strides = tuple(rng.choice([0, 1, 2, 3, 5, 8, 13, 40]) for _ in shape)
        got = memory.geometry_refs("n", 4, 9, shape, strides)
        want = [("n", 4, 9 + sum(i * s for i, s in zip(idx, strides))) for idx in itertools.product(*map(range, shape))]
        assert got.count == len(want) and list(got) == want
        assert [got[j] for j in (0, len(want) // 2, len(want) - 1)] == [want[0], want[len(want) // 2], want[-1]]
        lo, hi = sorted((rng.randrange(len(want) + 1), rng.randrange(len(want) + 1)))
        assert list(got.slice(lo, hi)) == want[lo:hi]
        grids += isinstance(got, Grid)
        assert refs_from_json(got.to_json()).to_json() == got.to_json()
    assert grids > 100
    whole = memory.geometry_refs("p", 0, 0, (256, 384, 8, 2, 2, 128), (1572864, 2048, 128, 1024, 786432, 1))
    assert isinstance(whole, Grid) and whole.count == 256 * 1572864 and len(whole.lanes) == 1
    assert whole[128 + 1] == ("p", 0, 786432 + 1) and whole[2 * 128] == ("p", 0, 1024)


def test_a_gathered_read_of_consecutive_rows_is_the_rows_reads_in_order(monkeypatch):
    """Rows that tile the storage and follow one another are read as one view: the sequence their own reads make, whatever
    wrote them, and what a row's read raises where one is unwritten."""
    rng = random.Random(77)
    R, W = 40, 6
    for trial in range(60):
        m = MemoryModel()
        m.alloc(StorageAlloc(1, 0x1000, R * W * 2, DEV, 0, "op"))
        table = ViewDesc(1, 0, (R, W), (W, 1), "bfloat16", DEV)
        storage: dict[int, tuple] = {}
        for k in range(rng.randrange(1, 9)):
            lo = rng.randrange(R)
            hi = rng.randrange(lo + 1, R + 1)
            v = ViewDesc(1, lo * W, (hi - lo, W), (W, 1), "bfloat16", DEV) if rng.random() < 0.7 else \
                ViewDesc(1, lo * W + 1, (hi - lo, 2), (W, 2), "bfloat16", DEV)
            refs = Affine("n", k, 0, v.numel)
            m.write(v, refs)
            for j, e in enumerate(logical_elems(v)):
                storage[e] = refs[j]
        idx = []
        for _ in range(rng.randrange(1, 5)):
            lo = rng.randrange(R)
            idx += range(lo, rng.randrange(lo + 1, min(R, lo + 12) + 1))
        exp = [storage.get(e) for i in idx for e in logical_elems(row_view(table, i))]
        for _ in range(2):   # the second read meets what the first one memoised
            if any(r is None for r in exp):
                with pytest.raises(Unresolved) as ei:
                    m.read_rows(table, idx)
                assert ei.value.view.shape == (W,)
            else:
                assert list(m.read_rows(table, idx)) == exp
    m = MemoryModel()
    m.alloc(StorageAlloc(1, 0x1000, R * W * 2, DEV, 0, "op"))
    m.write(table, Affine("p", 3, 0, R * W))
    reads = []
    monkeypatch.setattr(m, "read", lambda v, read=m.read: (reads.append(v.shape), read(v))[1])
    got = m.read_rows(table, [*range(8, 24), 30, *range(0, 3)])
    assert reads == [(16, W), (W,), (W,), (W,), (W,)] and got.count == 20 * W
    assert got.slice(0, 16 * W).to_json() == Affine("p", 3, 8 * W, 16 * W).to_json()
