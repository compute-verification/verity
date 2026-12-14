"""`Pieces` (row i reads the concatenation of its pieces) and the shared `Const` (one instance per value in the resolution), on the
toy profile of `test_fold_synthetic`: a read split into one piece per KV slot is the same Program as `GatherMany` of the slots, a
shared constant repeated across rows and parts is one instance per value and resolution (a piece of no copies too), and a piece's
unshared constant is refused."""

from __future__ import annotations

import dataclasses

import pytest
from verity.circuits.defs import bind

from tests.observe import test_fold_synthetic as T
from tests.observe.test_fold_synthetic import memory  # noqa: F401  (the real memory model, or the stub while it is a skeleton)
from verity_vllm.definitions.registry import b1
from verity_vllm.definitions.registry.dsa_topk_mask import (
    DsaButterflyRows,
    DsaButterflySettings,
    DsaTopKMask,
    butterfly_switches,
)
from verity_vllm.observe.events import ViewDesc
from verity_vllm.observe.fold.fold import FoldError, fold
from verity_vllm.observe.fold.resolver import (
    Compute,
    Const,
    Gather,
    GatherMany,
    Group,
    PerRow,
    Pieces,
    Profile,
    scratch_rows,
    whole_view,
)
from verity_vllm.observe.fold.views import row_view


def _attention(v_operand):
    """`test_fold_synthetic.p_attention` with K read as one piece per slot and V as `v_operand(view, slots)`."""
    def match(node, ctx):
        if node.op != "vllm.unified_attention_with_output.default" or len(node.children) != 1:
            return None
        ch = node.children[0]
        q3, kc, vc, out = ch.args[:4]
        k, v, parts = T._kv_flat(kc), T._kv_flat(vc), []
        for i, (req, p) in enumerate(ctx.start.rows):
            slots = tuple(T._slot(ctx, req, j) for j in range(p + 1))
            parts.append(Compute(bind(b1.AttentionV3, T=p + 1, NH=T.C["NH"], KVH=T.C["KVH"], D=T.C["D"], BN=T.BN), 1,
                                 (Gather(q3, (i,)), Pieces((tuple(row_view(k, s) for s in slots),)), v_operand(v, slots)),
                                 (Gather(out, (i,)),), (), node.enter.module or "", attribution=((req, p),)))
        return Group(tuple(parts), (node.id, ch.id), node.enter.module or "")
    return match


def _profile(attention):
    pats = [T.Pat(n, attention if n == "attention" else p.fn) for n, p in ((p.name, p) for p in T.PATTERNS)]
    return Profile("toy", pats, dict(T.C), T.weight_field, False)


def _zeros(v, slots):
    return Pieces(((Const(16, 0, "v0", shared=True, count=len(slots) * T.C["KVH"] * T.C["D"]),),))


def test_pieces_of_slot_rows_are_the_program_gather_many_of_the_slots_is(memory):
    a = fold(T.toy_log(), T.toy_profile(), strict=True)
    b = fold(T.toy_log(), _profile(_attention(lambda v, slots: GatherMany(v, (slots,)))), strict=True)
    c = fold(T.toy_log(), _profile(_attention(lambda v, slots: Pieces((tuple(row_view(v, s) for s in slots),)))), strict=True)
    assert a.digest == b.digest == c.digest


def test_a_shared_constant_is_one_instance_per_value_in_the_resolution(memory):
    r = fold(T.toy_log(), _profile(_attention(_zeros)), strict=True, with_program=False)
    attn = {m["resolution"] for m in r.instances if m["spec"].startswith("Attention_v3")}
    consts = [m["resolution"] for m in r.instances if m.get("const") and m["const"]["bits"] == "0x0000"]
    assert attn and sorted(consts) == sorted(attn), "one zero per attention resolution, whatever its rows and copies"


def test_a_shared_constant_of_no_copies_is_still_its_instance(memory):
    def padded(v, slots):
        return Pieces(((*_zeros(v, slots).rows[0], Const(16, 0xFFFF, "pad", shared=True, count=0)),))
    r = fold(T.toy_log(), _profile(_attention(padded)), strict=True, with_program=False)
    attn = {m["resolution"] for m in r.instances if m["spec"].startswith("Attention_v3")}
    pads = [m["resolution"] for m in r.instances if m.get("const") and m["const"]["bits"] == "0xffff"]
    assert attn and sorted(pads) == sorted(attn), "a Build rule's [c] * 0 still calls c"


def test_a_pieces_constant_that_is_not_shared_is_refused(memory):
    def unshared(v, slots):
        return Pieces(((Const(16, 0, "v0", count=len(slots) * T.C["KVH"] * T.C["D"]),),))
    with pytest.raises(FoldError, match="not a shared constant"):
        fold(T.toy_log(), _profile(_attention(unshared)), strict=True, with_program=False)


def _concentrated(node, ctx):
    """`test_fold_synthetic.p_attention` whose rows of two keys or more read V through the concentrator: a mask of the row's keys
    (every key, from constant scores), its settings and the rows it lists, the mask and the settings in fold-private bits."""
    if node.op != "vllm.unified_attention_with_output.default" or len(node.children) != 1:
        return None
    ch = node.children[0]
    q3, kc, vc, out = ch.args[:4]
    k, v, parts = T._kv_flat(kc), T._kv_flat(vc), []
    W = T.C["KVH"] * T.C["D"]
    for i, (req, p) in enumerate(ctx.start.rows):
        n, slots = p + 1, tuple(T._slot(ctx, req, j) for j in range(p + 1))
        vs: PerRow | GatherMany = GatherMany(v, (slots,))
        if n >= 2:
            mask, sw = scratch_rows(v, node.id, 0, 8 * i, 1, n), scratch_rows(v, node.id, 1, 64 * i, 1, butterfly_switches(n, n))
            rows = scratch_rows(v, node.id, 2, 8 * W * i, 1, n * W, v.dtype)
            parts += [Compute(bind(DsaTopKMask, N=n, TOPK=n), 1, (Pieces(((Const(32, 0, "score", shared=True, count=n),),)),),
                              (PerRow(mask),), (), "mask"),
                      Compute(bind(DsaButterflySettings, N=n, K=n), 1, (PerRow(mask),), (PerRow(sw),), (), "settings"),
                      Compute(bind(DsaButterflyRows, N=n, K=n, W=W, E=16), 1, (PerRow(sw), vs), (PerRow(rows),), (), "rows")]
            vs = PerRow(rows)
        parts.append(Compute(bind(b1.AttentionV3, T=n, NH=T.C["NH"], KVH=T.C["KVH"], D=T.C["D"], BN=T.BN), 1,
                             (Gather(q3, (i,)), GatherMany(k, (slots,)), vs), (Gather(out, (i,)),), (), node.enter.module or "",
                             attribution=((req, p),)))
    return Group(tuple(parts), (node.id, ch.id), node.enter.module or "")


def test_a_definitions_bits_pass_between_parts_in_fold_private_storage_and_only_there(memory):
    """A mask and a concentrator's settings are `Value<1>` leaves no device dtype states: a part writes them a bit an element of a
    fold-private "bool" view and a later part reads them there, under the Program's own width check; a device's bool view, a
    byte an element, takes no bit."""
    r = fold(T.toy_log(), _profile(_concentrated), strict=True)
    specs = [m["spec"] for m in r.instances]
    rows = [s for s in specs if s.startswith("DsaButterflyRows_v1")]
    assert rows and len(rows) == sum(s.startswith(k) for s in specs for k in ("DsaTopKMask_v1",)) == \
        sum(s.startswith("DsaButterflySettings_v1") for s in specs)
    assert set(rows) == {f"DsaButterflyRows_v1{{N={n},K={n},W=8,E=16}}" for n in (2, 3)}

    def on_the_device(node, ctx):
        g = _concentrated(node, ctx)
        if g is None:
            return None
        parts = [dataclasses.replace(p, outputs=(PerRow(dataclasses.replace(p.outputs[0].view, alloc=9001)),))
                 if p.hint == "mask" else p for p in g.parts]
        return dataclasses.replace(g, parts=tuple(parts))
    with pytest.raises(FoldError, match="1-bit leaves vs a bool view"):
        fold(T.toy_log(), _profile(on_the_device), strict=True, with_program=False)


def test_an_operand_names_its_one_view_and_pieces_name_none():
    """`verity_vllm.observe.fold.resolver.whole_view`: a table read by rows or by index is one view, pieces and a constant are none."""
    table = ViewDesc(7, 0, (3, 4), (4, 1), "float32", "cuda:0")
    assert whole_view(PerRow(table)) is table and whole_view(Gather(table, (2, 0))) is table
    for op in (Pieces(((row_view(table, 0),),)), Const(16, 0, "pad")):
        with pytest.raises(TypeError, match="names no one view"):
            whole_view(op)
