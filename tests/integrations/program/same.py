"""Compare each translated library circuit with the original, gate by gate.

Every wire gets a fingerprint: of its place, for an input, and of the gate and its operands' fingerprints, otherwise. A call's
outputs get one of the callee's name and all its arguments. So if every definition gives its outputs the same fingerprints in the
translation as in `verity.circuits.evaluation.bits.compile`, which the translator does not use, then by induction the two make the
same circuit, for every input. The AND, XOR and NOT counts have to agree too, which covers gates no output reads. A
fingerprint is 128 bits. An XOR with the constant zero counts as its other operand, since `compile` writes a copy so.

Nothing is expanded beyond one body, so size costs little, and a definition many circuits share is compared once.
Usage: same.py OUT.jsonl [PART/PARTS | START_OF_NAME ...], with a line for each circuit that has recorded counts, and then one for each definition in
them. All of them in one part need more than 15 GB.
"""
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parents[3]
sys.path[:0] = [str(ROOT / p) for p in (".", "library/circuits", "integrations/program", "tools/verity/circuit_check/src",
                                        "verity/protocols/proof/flock/prover/python")]
sys.setrecursionlimit(100_000)
np.seterr(over="ignore")
U = np.uint64
LANES = np.array([0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F], U)
KINDS = ("and", "xor", "not")


def lanes(x):
    return LANES.reshape((2,) + (1,) * (x.ndim - 1))


def stir(x):
    x = (x ^ (x >> U(30))) * U(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> U(27))) * U(0x94D049BB133111EB)
    return x ^ (x >> U(31))


def mix(a, b):
    return stir(stir(a + lanes(a)) * U(3) + b)


def seed(text, n=1):
    """Fingerprints for n places of something named."""
    import hashlib
    h = np.frombuffer(hashlib.sha256(text.encode()).digest()[:16], U).reshape(2, 1)
    return mix(np.repeat(h, n, 1), np.broadcast_to(np.arange(n, dtype=U), (2, n)))


ZERO, ONE = seed("zero"), seed("one")
GATES = {k: seed(k) for k in KINDS}


def two(kind, a, b):
    """Fingerprints of gates of one kind. The first axis is the lane."""
    k = GATES[kind].reshape((2,) + (1,) * (a.ndim - 1))
    if kind == "not":
        return mix(np.broadcast_to(k, a.shape), a)
    made = mix(mix(np.broadcast_to(k, a.shape), a), b)
    return np.where((b == ZERO.reshape(k.shape)).all(0), a, made) if kind == "xor" else made


def opaque(name, args, n):
    """The outputs of a call. args: (lane, argument, member). Gives (lane, output, member)."""
    places = seed("argument", args.shape[1])[:, :, None]
    whole = mix(np.broadcast_to(places, args.shape), args).sum(1, dtype=U)[:, None, :]
    outs = seed(name, n)[:, :, None]
    return mix(np.broadcast_to(outs, (2, n, args.shape[2])), np.broadcast_to(whole, (2, n, args.shape[2])))


def original(c):
    """The output fingerprints of a compiled body."""
    W = np.zeros((2, c.size), U)
    W[:, :1], W[:, 1:2] = ZERO, ONE
    W[:, 2:2 + c.n_params] = seed("input", c.n_params)
    for form, *f in c.steps:
        if form == "gates":
            for kind, out, a, b in f[0]:
                W[:, out] = two(KINDS[kind], W[:, a], W[:, b])
        elif form == "call":
            child, members, base, n = f
            for lo in range(0, len(members), 4096):
                m = members[lo:lo + 4096]
                got = opaque(child.target, W[:, m].transpose(0, 2, 1), n)
                W[:, base + lo * n:base + (lo + len(m)) * n] = got.transpose(0, 2, 1).reshape(2, -1)
        else:
            child, init, xs, shared, n, kept, base = f
            carry, at = W[:, init], base + kept
            for m in range(n):
                args = np.concatenate([carry] + [W[:, r[m * e:(m + 1) * e]] for r, e in xs] + [W[:, r] for r in shared], 1)
                got = opaque(child.target, args[:, :, None], len(child.ret_idx))[:, :, 0]
                carry, made = got[:, :kept], got[:, kept:]
                W[:, at:at + made.shape[1]] = made
                at += made.shape[1]
            W[:, base:base + kept] = carry
    return W[:, c.ret_idx]


def places(runs):
    out = []
    for first, n, d, *more in runs:
        k, e = more or (1, 0)
        out.append((first + np.arange(k)[:, None] * e + np.arange(n)[None] * d).reshape(-1))
    return np.concatenate(out) if out else np.empty(0, np.int64)


class Translated:
    def __init__(self, family, defs, same_as):
        self.names, self.gates, self.defs, self.same_as = family.tags, family.gates, defs, same_as
        self.wiring, self.widths = {}, {}

    def at(self, d, i):
        """The wires that field i of definition d reads."""
        if len(self.wiring) > 100_000:
            self.wiring.clear()
        if (d, i) not in self.wiring:
            self.wiring[d, i] = places(self.defs[d][i])
        return self.wiring[d, i]

    def end(self, d):
        """The `ret` a body ends in."""
        while self.defs[d][0] in ("let", "annotate"):
            d = self.defs[d][3 if self.defs[d][0] == "let" else 2]
        return d

    def kept(self, d):
        """How many wires of state a scan's step returns."""
        def size(s):
            return s[1] if s[0] == "axis" else size(s[1]) * size(s[2]) if s[0] == "prod" else size(s[1]) + size(s[2])
        end = self.defs[self.end(d)]
        assert end[0] == "ret" and end[2][0] == "sum", "a scan's step does not end in a state and a result"
        return size(end[2][1])

    def width(self, d):
        """How many wires come out."""
        if d not in self.widths:
            form, *f = self.defs[d]
            if form in ("let", "annotate"):
                n = self.width(self.end(d))
            else:
                assert form in ("prim", "ret"), form
                n = 1 if form == "prim" else len(self.at(d, 3))
            self.widths[d] = n
        return self.widths[d]

    def run(self, d, x, top=False):
        """x: (lane, wire, member)."""
        form, *f = self.defs[d]
        if form == "annotate" and not top:
            return opaque(self.same_as(self.names[f[0]]), x, self.width(f[1]))
        if form == "annotate":
            return self.run(f[1], x)
        if form == "prim":
            name = self.gates[f[1]]
            if name in KINDS:
                return two(name, x[:, 0], x[:, x.shape[1] - 1])[:, None]
            return np.broadcast_to((ZERO if name == "zero" else ONE)[:, :, None], (2, 1, x.shape[2]))
        if form == "scan":
            return self.scan(*f, x)
        room, used = [x], x.shape[1]
        W = np.zeros((2, max(2 * used, 64), x.shape[2]), U)
        W[:, :used] = x
        while form == "let":
            made = self.run(f[0], W[:, self.at(d, 2)])
            if used + made.shape[1] > W.shape[1]:
                more = np.zeros((2, 2 * (used + made.shape[1]), x.shape[2]), U)
                more[:, :used] = W[:, :used]
                W = more
            W[:, used:used + made.shape[1]] = made
            used += made.shape[1]
            d = f[2]
            form, *f = self.defs[d]
        assert form == "ret", form
        at = self.at(d, 3)
        assert not len(at) or at.max() < used, "a wire that does not exist"
        return W[:, at]

    def scan(self, n, step, x):
        kept, members = self.kept(step), x.shape[2]
        if not n:
            return x[:, :kept]
        each = (x.shape[1] - kept) // n
        assert kept + n * each == x.shape[1]
        state, items = x[:, :kept], x[:, kept:].reshape(2, n, each, members)
        end = self.end(step)
        if (self.at(end, 3)[:kept] == np.arange(kept)).all():  # no state changes, so the members run side by side
            out = []
            for lo in range(0, n, 4096):
                some = items[:, lo:lo + 4096]
                k = some.shape[1]
                given = np.concatenate([np.repeat(state[:, :, None], k, 2), some.transpose(0, 2, 1, 3)], 1)
                got = self.run(step, given.reshape(2, kept + each, k * members))[:, kept:]
                out.append(got.reshape(2, -1, k, members).transpose(0, 2, 1, 3).reshape(2, -1, members))
            return np.concatenate([state, *out], 1)
        out = []
        for i in range(n):
            got = self.run(step, np.concatenate([state, items[:, i]], 1))
            state = got[:, :kept]
            out.append(got[:, kept:])
        return np.concatenate([state, *out], 1)


def main(path, *which):
    import warnings

    from circuit_check import sidecars, targets
    from verity.circuits.boolean import gate_kind, is_constant_bit
    from library import circuit
    from verity.circuits.defs import PrimitiveDefinition
    from verity.circuits.evaluation.bits import compile as compile_bits
    from verity.circuits.population import BIT_OF_ID, WORD_OF_ID
    from verity.circuits.program import boolean_body
    from verity_program import frontend, library
    from verity_program.frontend import read, write

    warnings.simplefilter("ignore")
    targets.load_registries()
    targets.preload()
    targets.suite = dict
    pins = {k: v["and"] for k, v in sidecars.load_pins()["definitions"].items() if "and" in v}
    names = sorted(pins)
    if which and which[0][0].isdigit():
        i, n = map(int, which[0].split("/"))
        names = names[len(names) * (i - 1) // n:len(names) * i // n]  # neighbours share definitions
    elif which:
        names = [n for n in names if n.startswith(which)]
    seen, roots, rows = {}, {}, {}

    class Recording(library.Library):
        def define(self, fn):
            seen.setdefault(fn.id, fn)
            return super().define(fn)

    start = time.time()
    with frontend.BUILDING:
        made = Recording()
        frontend.MODULE = made.module
        try:
            for i, name in enumerate(names):
                if i % 100 == 0:
                    print(i, len(made.made), "definitions", len(made.module.defs), f"{time.time() - start:.0f} s", flush=True)
                try:
                    fn = circuit(name)
                    roots[name] = fn.id
                    made.define(fn)
                except Exception as e:
                    made.module.scopes.clear()
                    rows[name] = dict(id=name, error=f"{type(e).__name__}: {e}"[:200])
        finally:
            frontend.MODULE = None
    family, defs = made.family, list(made.module.defs)
    data = write(family, defs)
    number, again = read(data)  # compare what the file says
    made.module.defs, made.module.listed = {}, []
    del defs
    print(f"{len(names)} circuits, {len(made.made)} definitions in one file of {len(data)} bytes, {time.time() - start:.0f} s", flush=True)

    def body(fn):
        """What a word operation stands for."""
        return boolean_body(fn) if isinstance(fn, PrimitiveDefinition) else fn
    others = {}

    def same_as(name):
        if name not in others:
            others[name] = body(seen[name]).id
        return others[name]
    new = Translated(family, again, same_as)

    # The counts of every definition, in one pass.
    counts = []
    for form, *f in again:
        if form == "prim":
            counts.append(np.array([int(family.gates[f[1]] == k) for k in KINDS], object))
        else:
            counts.append(counts[f[0]] + counts[f[2]] if form == "let" else counts[f[1]] if form == "annotate"
                          else f[0] * counts[f[1]] if form == "scan" else np.zeros(3, object))
    result, below = {}, {}
    for i, (name, (d, out)) in enumerate(made.made.items()):
        fn = seen[name]
        try:
            if isinstance(fn, PrimitiveDefinition) and (gate_kind(fn) or is_constant_bit(fn)):
                want = gate_kind(fn)
                k, n = want or ("one" if fn.evaluate() else "zero", 0)
                x = seed("input", n)
                xs = [x[:, i:i + 1] for i in range(n)]
                while len(xs) > 2:
                    xs = [two(k, *xs[i:i + 2]) if i + 1 < len(xs) else xs[i] for i in range(0, len(xs), 2)]
                meant = two(k, xs[0], xs[-1]) if want else ZERO if k == "zero" else ONE
                result[name] = "same" if (new.run(d, x[:, :, None])[:, :, 0] == meant).all() else "gate differs"
                below[name] = ()
                continue
            if bit := BIT_OF_ID.fullmatch(name) or WORD_OF_ID.fullmatch(name):
                x = seed("input", int(bit[1]))
                want = x[:, int(bit[2])][:, None] if len(bit.groups()) > 1 else x
                result[name], below[name] = "same" if (new.run(d, x[:, :, None])[:, :, 0] == want).all() else "wires differ", ()
                continue
            if isinstance(fn, PrimitiveDefinition):  # it is a call of its Boolean body and nothing else
                form, _, inner = again[d]
                ok = form == "annotate" and again[inner][0] == "annotate" and family.tags[again[inner][1]] == body(fn).id
                result[name], below[name] = "same" if ok else "body differs", (body(fn).id,)
                continue
            c = compile_bits(fn, words=True)
            x = seed("input", c.n_params)[:, :, None]
            got, want = new.run(d, x, top=True)[:, :, 0], original(c)
            result[name] = ("same" if got.shape == want.shape and (got == want).all() else "wires differ") if (
                [c.counts[k] for k in KINDS] == list(counts[d])) else "counts differ"
            below[name] = tuple({n.fn.id for n in fn.body.nodes})
        except Exception as e:
            result[name], below[name] = f"{type(e).__name__}: {e}"[:200], ()
        if i % 500 == 0:
            print(i, name[:60], result[name][:60], f"{time.time() - start:.0f} s", flush=True)
    print("definitions:", Counter(v if v in ("same", "wires differ", "counts differ") else v[:70] for v in result.values()))

    whole = {}

    def reached(name):
        """Why a circuit is not the same: the first definition in it that isn't, or None."""
        if name not in whole:
            whole[name] = None if result.get(name) == "same" else f"{name}: {result.get(name)}"
            whole[name] = whole[name] or next((r for b in below[name] if (r := reached(b))), None)
        return whole[name]
    for name in names:
        if name not in rows:
            bad = reached(roots[name])
            total = counts[made.made[roots[name]][0]]
            rows[name] = dict(id=name, same=bad is None, **({"why": bad[:300]} if bad else {}),
                              gates=dict(zip(KINDS, map(int, total))), recorded=int(total[0]) == pins[name])
    Path(path).write_text("".join(json.dumps(rows[k]) + "\n" for k in sorted(rows)) + "".join(
        json.dumps(dict(definition=k, same=reached(k) is None)) + "\n" for k in sorted(result)))
    print("circuits:", Counter("same" if r.get("same") else "differs" if "same" in r else r["error"].split(":")[0] for r in rows.values()),
          f"{time.time() - start:.0f} s")
    return family, again, made, data


if __name__ == "__main__":
    main(*sys.argv[1:])
