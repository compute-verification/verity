"""`PrefixRows`: the leading rows of a table many gathered operands read. As a sequence it is the tuple of those rows; read
through the memory model it is what a gathered read of that tuple returns, whatever was read, written, freed or carried
before; and the rows of a step that each read a prefix of one table cost the table's rows once, not rows × keys."""

from __future__ import annotations

import dataclasses
import random

import pytest
from verity.circuits.refs import Affine

from tests.observe.test_memory_refs_semantics import (
    DEV,
    logical_elems,
    rand_refs,
    rand_view,
)
from tests.observe.test_patterns_synthetic import BS, context, decode_step
from verity_vllm.observe.events import StorageAlloc, ViewDesc
from verity_vllm.observe.fold.memory import MemoryModel, Unresolved
from verity_vllm.observe.fold.patterns import GeometryError, kv_slots
from verity_vllm.observe.fold.patterns.kv_cache import kv_slot_rows
from verity_vllm.observe.fold.prefix_rows import PrefixRows, RowTable
from verity_vllm.observe.fold.resolver import GatherMany, operand_view
from verity_vllm.observe.fold.views import row_view, rows_view


def test_a_prefix_is_the_tuple_of_its_tables_leading_rows():
    table = RowTable(iter([4, 5, 6, 9, 2, 3]))
    p = PrefixRows(table, 4)
    assert len(p) == 4 and list(p) == [4, 5, 6, 9] and p == (4, 5, 6, 9) and p in [(4, 5, 6, 9)] and p == [4, 5, 6, 9]
    assert p != (4, 5, 6) and p != (4, 5, 6, 8) and p != 4 and hash(p) == hash((4, 5, 6, 9))
    assert (p[0], p[3], p[-1], p[-4], p[1:3], p[::-1]) == (4, 9, 9, 4, (5, 6), (9, 6, 5, 4))
    for i in (4, -5):
        with pytest.raises(IndexError):
            p[i]
    assert p == PrefixRows(table, 4) and p != PrefixRows(table, 3) and p == PrefixRows(RowTable((4, 5, 6, 9, 7)), 4)
    assert GatherMany(ViewDesc(1, 0, (16, 2), (2, 1), "bfloat16", DEV), (p,)) == GatherMany(
        ViewDesc(1, 0, (16, 2), (2, 1), "bfloat16", DEV), ((4, 5, 6, 9),))
    # what every prefix shares: the run its first rows make, the largest row so far, and the table under a map
    assert [PrefixRows(table, n).one_run for n in range(7)] == [True, True, True, True, False, False, False]
    assert [PrefixRows(table, n).most() for n in range(7)] == [-1, 4, 5, 6, 9, 9, 9]
    doubled = p.mapped("doubled", lambda r: 2 * r)
    assert doubled == (8, 10, 12, 18) and PrefixRows(table, 6).mapped("doubled", None).table is doubled.table, "one map a key"
    with pytest.raises(ValueError, match="the first 7 rows of a table of 6"):
        PrefixRows(table, 7)


def test_an_operand_of_a_prefix_names_its_run_of_rows_or_the_table():
    cache = ViewDesc(1, 0, (16, 2), (2, 1), "bfloat16", DEV)
    table = RowTable((4, 5, 6, 9))
    op = GatherMany(cache, (PrefixRows(table, 3), PrefixRows(table, 4), PrefixRows(table, 0)))
    assert operand_view(op, 0) == rows_view(cache, 4, 7) == operand_view(GatherMany(cache, ((4, 5, 6),)), 0)
    assert operand_view(op, 1) == cache == operand_view(GatherMany(cache, ((4, 5, 6, 9),)), 0)
    assert operand_view(op, 2) == cache == operand_view(GatherMany(cache, ((),)), 0)


def test_a_prefix_reads_as_the_gathered_read_of_its_rows_through_writes_frees_and_generations():
    """The log a prefix's read is cut from must be invisible: after any interleaving of writes (whole rows, views cutting
    through rows), frees and generations, a prefix of any length reads exactly what its rows hold now."""
    rng = random.Random(2027)
    N = 96
    for _trial in range(80):
        m = MemoryModel()
        gen = 0
        m.alloc(StorageAlloc(1, 0x1000, N * 2, DEV, gen, "op"))
        storage: dict[int, tuple] = {}
        rows = rng.randrange(2, 9)
        inner = tuple(rng.randrange(1, 4) for _ in range(rng.randrange(0, 3)))
        views = [rand_view(rng, 1, N, "bfloat16", shape=(rows,) + inner) for _ in range(rng.randrange(1, 3))]
        tables = [RowTable(rng.choice([list(range(rows)), [rng.randrange(rows) for _ in range(rng.randrange(1, 12))]]))
                  for _ in range(3)]
        k = 0
        for _ in range(80):
            op = rng.random()
            if op < 0.25:
                v = rand_view(rng, 1, N, "bfloat16") if rng.random() < 0.5 else row_view(rng.choice(views), rng.randrange(rows))
                k += 1
                refs = rand_refs(rng, k, v.numel)
                m.write(v, refs)
                for j, e in enumerate(logical_elems(v)):
                    storage[e] = refs[j]
            elif op < 0.30:
                m.free(1)
                storage.clear()
                gen += rng.random() < 0.5
                m.alloc(StorageAlloc(1, 0x1000, N * 2, DEV, gen, "op"))
            else:
                v, table = rng.choice(views), rng.choice(tables)
                n = rng.randrange(len(table.rows) + 1)
                exp = [storage.get(e) for i in table.rows[:n] for e in logical_elems(row_view(v, i))]
                if any(r is None for r in exp):
                    with pytest.raises(Unresolved):
                        m.read_rows(v, PrefixRows(table, n))
                else:
                    got = m.read_rows(v, PrefixRows(table, n))
                    assert got.count == len(exp) and list(got) == exp


def test_the_rows_of_a_step_that_read_prefixes_of_one_table_read_each_of_its_rows_once(monkeypatch):
    """A prefill's row at position p reads its request's first p + 1 keys. Each key is written by its own call, so no read
    merges them: as tuples the rows read rows × keys / 2 key rows, as prefixes each key once."""
    K, W = 600, 4
    m = MemoryModel()
    m.alloc(StorageAlloc(1, 0x1000, 2 * K * W, DEV, 0, "op"))
    cache = ViewDesc(1, 0, (K, W), (W, 1), "bfloat16", DEV)
    slots = [(7 * i) % K for i in range(K)]         # blocks in no order
    for i, s in enumerate(slots):
        m.write(row_view(cache, s), Affine("n", i, 0, W))
    read, elements = MemoryModel.read, [0]

    def counted(self, view):
        elements[0] += view.numel
        return read(self, view)

    monkeypatch.setattr(MemoryModel, "read", counted)
    table = RowTable(slots)
    for n in range(1, K + 1):
        got = m.read_rows(cache, PrefixRows(table, n))
        assert got.count == n * W and (got[0], got[-1]) == (("n", 0, 0), ("n", n - 1, W - 1))
    assert elements[0] == K * W, "each key row read once"
    assert list(m.read_rows(cache, PrefixRows(table, 5))) == [("n", i, j) for i in range(5) for j in range(W)]
    assert elements[0] == K * W, "a shorter read is cut from the log"
    # a write of one row drops the log: the next read sees it (the rows it left are the allocation's memo of rows)
    m.write(row_view(cache, slots[2]), Affine("n", 9999, 0, W))
    assert list(m.read_rows(cache, PrefixRows(table, 4)))[2 * W:3 * W] == [("n", 9999, j) for j in range(W)]
    assert elements[0] == K * W + W


def test_a_prefix_carries_the_rows_it_reads_once_and_a_longer_one_the_rows_past_them():
    m = MemoryModel()
    issued = []

    def carried(run):
        issued.append((run.offset, run.numel))
        return Affine("p", 7, 100 * len(issued), run.numel)

    m.carried = carried
    cache = ViewDesc(1, 0, (8, 4), (4, 1), "bfloat16", DEV)
    m.write(row_view(cache, 2), Affine("n", 3, 0, 4))
    table = RowTable((0, 1, 2, 3, 6))
    first = [("p", 7, 100 + i) for i in range(8)] + [("n", 3, i) for i in range(4)]
    assert list(m.read_rows(cache, PrefixRows(table, 3))) == first and issued == [(0, 8)]
    assert list(m.read_rows(cache, PrefixRows(table, 5))) == first + [("p", 7, 200 + i) for i in range(4)] + [
        ("p", 7, 300 + i) for i in range(4)]
    assert issued == [(0, 8), (12, 4), (24, 4)]
    assert list(m.read_rows(cache, PrefixRows(table, 2))) == first[:8] and len(issued) == 3
    assert list(m.read_rows(cache, PrefixRows(table, 5))) == list(m.read_rows(cache, (0, 1, 2, 3, 6))) and len(issued) == 3


def test_a_requests_slot_rows_are_its_kv_slots_and_one_table_a_request_and_group():
    _events, start = decode_step()
    ctx = context(start, None)
    for T in (1, BS, BS + 1, 33):
        assert kv_slot_rows(ctx, "r0", T) == kv_slots(ctx, "r0", T)
    assert kv_slot_rows(ctx, "r0", 3).table is kv_slot_rows(ctx, "r0", 33).table, "the step's rows share the request's table"
    covered = len(start.block_tables["r0"]) * BS
    for fn in (kv_slots, kv_slot_rows):
        with pytest.raises(GeometryError, match=f"covers {covered} positions < T={covered + 1}"):
            fn(ctx, "r0", covered + 1)
        with pytest.raises(GeometryError, match="no block table for request 'nobody'"):
            fn(ctx, "nobody", 1)
    layers = ("model.layers.0.self_attn.attn", "model.layers.1.self_attn.attn")
    groups = [{"layers": [layer], "block_size": BS, "block_tables": {"r0": [b + 8 * g for b in start.block_tables["r0"]]},
               "slot_mapping": []} for g, layer in enumerate(layers)]
    two = context(dataclasses.replace(start, kv_groups=groups), None)
    a, b = (kv_slot_rows(two, "r0", 33, layer=layer) for layer in layers)
    assert a == kv_slots(two, "r0", 33, layer=layers[0]) and b == tuple(s + 8 * BS for s in a) and a.table is not b.table
    assert kv_slot_rows(two, "r0", 2, layer=layers[1]).table is b.table
