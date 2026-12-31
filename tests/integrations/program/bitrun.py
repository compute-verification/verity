"""Run a program on bits on many inputs at once, 64 to a word. Core's `execute` is the reference. `lowered.py` compares the two."""
import numpy as np

U = np.uint64
GATES = [lambda x: np.zeros((1, x.shape[1]), U), lambda x: np.full((1, x.shape[1]), ~U(0)), lambda x: ~x, lambda x: x[:1] & x[1:],
         lambda x: x[:1] ^ x[1:]]


def wires(runs):
    out = [(a + np.arange((m or (1, 0))[0])[:, None] * (m or (1, 0))[1] + np.arange(n) * d).reshape(-1) for a, n, d, *m in runs]
    return np.concatenate(out) if out else np.empty(0, np.int64)


class Run:
    """`words`, by the name of a call, does the call on whole arrays instead of running its gates."""

    def __init__(self, defs, names=(), words=None, cases=64):
        self.defs, self.names, self.words, self.at, self.states = defs, names, words or {}, {}, {}
        self.used = np.full(-(-cases // 64), ~U(0))  # the bits of each word that hold a case
        if cases % 64:
            self.used[-1] = U(2 ** (cases % 64) - 1)

    def reads(self, d, i):
        if (d, i) not in self.at:
            self.at[d, i] = wires(self.defs[d][i])
        return self.at[d, i]

    def kept(self, d):
        if d not in self.states:
            self.states[d] = self.state(d)
        return self.states[d]

    def state(self, d):
        from verity_program.lower import frontend_size
        while self.defs[d][0] in ("let", "annotate"):
            d = self.defs[d][3 if self.defs[d][0] == "let" else 2]
        return frontend_size(self.defs[d][2][1])

    def __call__(self, d, x):
        form, *f = self.defs[d]
        if form == "prim":
            return GATES[f[1]](x)
        if form == "annotate":
            f_ = self.words.get(self.names[f[0]]) if self.words else None
            return f_(x) if f_ else self(f[1], x)
        if form == "branch":  # one arm if every case takes it, or else both and a choice for each case
            s = x[f[0]:f[0] + 1]
            taken = s[0] & self.used
            if not taken.any() or (taken == self.used).all():
                return self(f[1] if taken.any() else f[2], x)
            a, b = self(f[1], x), self(f[2], x)
            return a & s | b & ~s
        if form == "scan":
            n, step = f
            kept = self.kept(step)
            state, items, out = x[:kept], x[kept:], []
            each = len(items) // n if n else 0
            for i in range(n):
                got = self(step, np.concatenate([state, items[i * each:(i + 1) * each]]))
                state = got[:kept]
                out.append(got[kept:])
            return np.concatenate([state, *out])
        W, used = np.empty((max(64, 2 * len(x)), x.shape[1]), U), len(x)
        W[:used] = x
        while form == "let":
            got = self(f[0], W[self.reads(d, 2)])
            if used + len(got) > len(W):
                W = np.concatenate([W[:used], np.empty((used + 2 * len(got), x.shape[1]), U)])
            W[used:used + len(got)] = got
            used, d = used + len(got), f[2]
            form, *f = self.defs[d]
        return W[self.reads(d, 3)]


def evaluate(defs, cases):
    """One list of output bits for each list of input bits."""
    bits = np.array(cases, np.uint8)
    n = len(bits)
    packed = np.zeros((bits.shape[1], -(-n // 64) * 8), np.uint8)
    packed[:, :-(-n // 8)] = np.packbits(bits.T, axis=1, bitorder="little")
    got = Run(defs, cases=n)(len(defs) - 1, packed.view("<u8").astype(U))
    return np.unpackbits(np.ascontiguousarray(got.astype("<u8")).view(np.uint8), axis=1, bitorder="little")[:, :n].T.tolist()
