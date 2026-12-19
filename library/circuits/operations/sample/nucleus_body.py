"""The split top-p pipeline's operations as a composite body: `BodyEngine` emits each operation's instances as one batch of
its word gate, and `live` replays such a body with only the gates its return reads."""
from __future__ import annotations

import hashlib
from collections.abc import Sequence

import numpy as np
from verity.circuits.defs import PrimitiveDefinition, SpecializedDefinition
from verity.circuits.intervals import full
from verity.circuits.liveness import Liveness
from verity.circuits.ops.prims import const
from verity.circuits.ops.scalar import BIT, F32, I32
from verity.circuits.refs import Affine, Coll, Concat, Explicit, Refs, Strided, concat
from verity.circuits.types import Array

from operations.sample.nucleus_keep import Engine, Vec
from operations.sample.nucleus_words import CW, GATES, M32, SIG

__all__ = ["BodyEngine", "live"]

_TYPE = {1: BIT, 32: F32, CW: I32}
#: a call of at most this many elements is also value-numbered element by element
SMALL = 64
#: a leaf `live` left out (no code: a node's codes are >= 0, a parameter's above -2^63)
_GONE = np.iinfo(np.int64).min


def _code(ref) -> int:
    """A reference as an int64: ``idx << 32 | leaf`` for a node's leaf, ``-1 -`` that for a parameter's."""
    space, idx, leaf = ref
    c = (idx << 32) | leaf
    return c if space == "n" else -1 - c


def _codes(r: Refs) -> np.ndarray:
    if isinstance(r, Concat):
        return np.concatenate([_codes(p) for p in r.parts]) if r.parts else np.zeros(0, np.int64)
    if isinstance(r, Explicit):
        return np.array([_code(x) for x in r.items], np.int64)
    j = np.arange(r.count, dtype=np.int64)
    if isinstance(r, Affine):
        leaf = r.base + j
    elif isinstance(r, Strided):
        leaf = r.base + (j // r.inner) * r.outer_stride + (j % r.inner) * r.inner_stride
    else:
        raise TypeError(f"a reference sequence of an unknown form, {type(r).__name__}")
    c = (np.int64(r.idx) << 32) | leaf
    return -1 - c if r.space == "p" else c


def _refs(codes: np.ndarray):
    """The references of ``codes`` (one per element), as affine and strided runs where they are."""
    codes = np.asarray(codes, dtype=np.int64)
    n = len(codes)
    if n == 0:
        return Explicit(())
    neg = codes < 0
    key = np.where(neg, -1 - codes, codes)
    idx, leaf = key >> 32, key & M32
    same = (neg[1:] == neg[:-1]) & (idx[1:] == idx[:-1])
    st = leaf[1:] - leaf[:-1]
    # pair t (elements t, t+1) continues pair t - 1's run: the same array and the same step
    cont = np.zeros(max(n - 1, 0), bool)
    if n > 2:
        cont[1:] = same[1:] & same[:-1] & (st[1:] == st[:-1])
    # the first pair from t on that does not continue (n - 1: none)
    brk = np.where(~cont, np.arange(n - 1), n - 1)
    nxt = np.minimum.accumulate(brk[::-1])[::-1] if n > 1 else brk

    def ref(i):
        return ("p" if neg[i] else "n", int(idx[i]), int(leaf[i]))

    parts, i = [], 0
    while i < n:
        if i == n - 1 or not same[i]:
            parts.append(Explicit((ref(i),)))
            i += 1
            continue
        last = int(nxt[i + 1]) - 1 if i + 1 < n - 1 else i      # the run's last pair
        m = last - i + 2
        space, ix, base, step = ("p" if neg[i] else "n"), int(idx[i]), int(leaf[i]), int(st[i])
        parts.append(Affine(space, ix, base, m) if step == 1 else Strided(space, ix, base, 1, step, 0, m))
        i += m
    return concat(parts) if len(parts) > 1 else parts[0]


class _Calls:
    """A word gate's body's calls on m elements at once (`BodyEngine.vcall`)."""

    def __init__(self, E, m):
        self.E, self.m = E, m

    def call(self, prim, *ops):
        return self.E.vcall(prim, list(ops), self.m)

    @staticmethod
    def c(v, w=32):
        return ("c", int(v), w)


class BodyEngine(Engine):
    """The engine inside a composite body: each operation's instances are one batch of its word gate, and a constant is a
    constant node."""

    def __init__(self, B):
        super().__init__(0)
        self.B = B
        self._consts: dict = {}
        #: (word gate, operand references) -> the gates that compute it: an operation the pipeline repeats on the same operands
        #: (a round's stop test) is computed once
        self._made: dict = {}
        self._small: dict = {}

    def _const(self, w: int, v: int) -> Coll:
        key = (32 if w == CW else w, int(v))
        if key not in self._consts:
            self._consts[key] = self.B.call(const(*key))
        return self._consts[key]

    def _const_refs(self, kv, w):
        return np.array([_code(self._const(w, v).refs[0]) for v in np.asarray(kv).tolist()], np.int64)

    def param(self, coll: Coll, w: int) -> Vec:
        n = len(coll.refs)
        return Vec(w, np.zeros(n, bool), np.zeros(n, np.uint64), None, np.array([_code(r) for r in coll.refs], np.int64))

    def instances(self, name, key, args, sel, d, r):
        """Emit the instances ``sel`` of ``name``: its word gate as one batch, or its body as batches of word gates, each gate
        value-numbered (`vcall`)."""
        self.counts[(self.path, name, key)] += len(sel)
        ops = []
        for a, c, kind in zip(args, key, SIG[name][0]):
            ops.append(("c", int(c), 1 if kind == "b" else 32) if c is not None else a.r[sel])
        fn, extra = GATES[name]
        ops += [("c", v, w) for v, w in extra]
        k = _Calls(self, len(sel))
        out = k.call(fn, *ops) if isinstance(fn, PrimitiveDefinition) else fn(k, *ops)
        r[sel] = out if not isinstance(out, tuple) else self._const_refs([out[1]], out[2])[0]

    def vcall(self, prim: PrimitiveDefinition, ops: list, m: int):
        """``prim`` on m elements; an operand is ``("c", value, width)`` or an array of m references. Returns the m references,
        or a constant when every operand is one. The same call on the same operand arrays, and a repeated element within a
        call, reuse the gates made, so no value is computed twice."""
        if all(isinstance(o, tuple) for o in ops):
            return ("c", int(prim.evaluate(*(o[1] for o in ops))), prim.ret.w)
        cols = [np.full(m, -2 - o[1], np.int64) if isinstance(o, tuple) else np.asarray(o, np.int64) for o in ops]
        grid = np.ascontiguousarray(np.stack(cols, 1))
        key = (prim.id, hashlib.sha256(grid.tobytes()).digest())
        hit = self._made.get(key)
        if hit is not None:
            return hit.copy()
        _uniq, first, inv = np.unique(grid, axis=0, return_index=True, return_inverse=True)
        inv = inv.reshape(-1)
        made = np.zeros(m, np.int64)
        old = np.zeros(m, bool)
        if m <= SMALL:
            for t in first.tolist():
                hit = self._small.get((prim.id, tuple(grid[t].tolist())))
                if hit is not None:
                    made[t], old[t] = hit, True
        todo = np.sort(first[~old[first]])
        if len(todo):
            colls, axes = [], []
            for o, (_n, t) in zip(ops, prim.params):
                if isinstance(o, tuple):
                    colls.append(self._const(o[2], o[1]))
                    axes.append(None)
                else:
                    colls.append(Coll(Array(len(todo), t), _refs(np.asarray(o, np.int64)[todo])))
                    axes.append(0)
            res = self.B.batch(prim, *colls, axes=tuple(axes))
            if isinstance(res.refs, Affine) and res.refs.space == "n":
                made[todo] = (np.int64(res.refs.idx) << 32) | (res.refs.base + np.arange(len(todo), dtype=np.int64))
            else:
                made[todo] = [_code(x) for x in res.refs]
            if m <= SMALL:
                for t in todo.tolist():
                    self._small[(prim.id, tuple(grid[t].tolist()))] = made[t]
        out = made[first[inv]]
        self._made[key] = out
        return out.copy()

    def result(self, v: Vec, w: int) -> Coll:
        codes = v.r.copy()
        if v.k.any():
            codes[v.k] = self._const_refs(v.kv[v.k], w)
        return Coll(Array(len(v), _TYPE[w]), _refs(codes))


def live(B, sd: SpecializedDefinition, args: Sequence[Coll]) -> Coll:
    """``sd``'s body emitted into ``B`` over ``args`` with only the gates its return depends on: a node nothing live reads is
    left out, and a batch keeps the members something live reads. The body is primitive calls and batches of primitives (a
    `BodyEngine`'s), so each kept gate is the same primitive on the same operands."""
    body = sd.body
    lv = Liveness(transitive=True).analyse(sd, full(body.ret_type.leaves))
    if lv.approximate:
        raise ValueError(f"{sd.name}: a batch's live members were over-approximated, so its replay would keep dead gates")
    params = [_codes(a.refs) for a in args]
    new: dict[int, np.ndarray] = {}

    def moved(codes: np.ndarray) -> Refs:
        out = np.empty_like(codes)
        node = codes >= 0
        key = np.where(node, codes, -1 - codes)
        idx, leaf = key >> 32, key & M32
        for i in np.unique(idx[~node]).tolist():
            at = ~node & (idx == i)
            out[at] = params[i][leaf[at]]
        for i in np.unique(idx[node]).tolist():
            at = node & (idx == i)
            out[at] = new[i][leaf[at]]
        assert (out != _GONE).all(), f"{sd.name}: a live gate reads one left out"
        return _refs(out)

    for k, n in enumerate(body.nodes):
        if not lv.node_live[k]:
            continue
        if not isinstance(n.fn, PrimitiveDefinition) or n.form not in ("primitive", "batch"):
            raise ValueError(f"{sd.name}: node {k} is a {n.form} of {n.fn.name}; live emits primitives and their batches")
        if n.form == "primitive":
            new[k] = _codes(B.call(n.fn, *(Coll(a.type, moved(_codes(a.refs))) for a in n.args)).refs)
            continue
        leaves = n.fn.ret.leaves
        m = np.unique(np.concatenate([np.arange(lo // leaves, (hi - 1) // leaves + 1) for lo, hi in lv.node_live[k]]))
        colls = []
        for a, ax in zip(n.args, n.axes):
            if ax is None:
                colls.append(Coll(a.type, moved(_codes(a.refs))))
                continue
            assert ax == 0, f"{sd.name}: node {k} batches along axis {ax}"
            per = a.type.elem.leaves
            colls.append(Coll(Array(len(m), a.type.elem), moved(_codes(a.refs)[(m[:, None] * per + np.arange(per)).reshape(-1)])))
        out = np.full(n.n * leaves, _GONE, np.int64)
        out[(m[:, None] * leaves + np.arange(leaves)).reshape(-1)] = _codes(B.batch(n.fn, *colls, axes=n.axes, n=len(m)).refs)
        new[k] = out
    return Coll(body.ret_type, moved(_codes(body.ret)))
