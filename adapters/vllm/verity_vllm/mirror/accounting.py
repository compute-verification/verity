"""A forced read and a forced multiply, inside vLLM and inside its program.

A protocol says what changes in every linear layer of the model's body, twice: as the program the constructions wrote
(`supplied.py`), and as the code vLLM runs. `verity_vllm.integration` puts both in together. Each step has its
own challenge, given to `begin` once the step's schedule is fixed.

    attach(sites)        change vLLM's layers, given as (name, module)
    begin(challenge)     make what the layers read in this step, and give the answers known before they run
    program(...)         the same, in the program
    stored, numbers      what the program is given instead of the weights a protocol keeps

These show where a protocol plugs in. They are not secure: the noise is a 16-bit generator, one left mask serves every row
of a step, and the read's digest is a linear one.
"""
import math
import numpy as np
import torch
from . import from_torch, supplied
from .from_torch import Tensor
from verity_program import frontend, places
from verity_program.frontend import Array, Wire, array, gate, named, pack, scan_with, size
from verity_program.places import Places

def sites(model):
    """The linear layers of the model's body. The layer that scores tokens is not one, nor is a convolution, whose weight
    vLLM's Mamba layers keep in the same kind of module."""
    from vllm.model_executor.layers.linear import LinearBase
    return [(name, m) for name, m in model.named_modules() if isinstance(m, LinearBase) and m.weight.dim() == 2]


class ForcedReads:
    """The layers' weights are kept encoded. Each step decodes every block and answers the challenge on its encoding.
    A block is `rows` × `columns` 16-bit words, and a bfloat16 weight is one word."""
    name, rows, columns = "forced read", 16, 16
    challenge = rows

    def attach(self, sites):
        self.sites, area = sites, self.rows * self.columns
        assert all(m.weight.dtype == torch.bfloat16 for _, m in sites), "only bfloat16 weights are one word each"
        words = np.concatenate([m.weight.detach().contiguous().view(torch.int16).numpy().view(np.uint16).ravel() for _, m in sites])
        blocks = np.pad(words, (0, -len(words) % area)).reshape(-1, self.rows, self.columns)
        self.key = np.random.default_rng(0).integers(0, 1 << 16, blocks.shape, np.uint16)
        self.encoded = self.key - blocks
        self.stored = array(len(blocks), ("record", tuple, (array(area), array(area))))
        self.answers = len(blocks) * self.columns
        self.end()

    @property
    def numbers(self):
        return np.stack([self.key, self.encoded], 1).astype(np.uint32).ravel()

    def begin(self, s):
        self.fill((self.key - self.encoded).ravel())
        return (np.array(s, np.uint16)[:, None] * self.encoded).sum(1, dtype=np.uint16).ravel().tolist()

    def part(self, k, s, answers):
        """One block's read: its inputs and outputs, in its program's order."""
        flat = lambda x: x.astype(np.uint32).ravel().tolist()
        return (flat(self.key[k]) + flat(self.encoded[k]) + list(s),
                flat(self.key[k] - self.encoded[k]) + self.answer(k, answers))

    def answer(self, k, answers):
        return answers[k * self.columns:(k + 1) * self.columns]

    def end(self):
        """Between steps no layer holds its weights."""
        self.fill(np.full(sum(m.weight.numel() for _, m in self.sites), 0x7FC0, np.uint16))

    def fill(self, words):
        at = 0
        for _, m in self.sites:
            w = m.weight.data
            w.copy_(torch.from_numpy(words[at:at + w.numel()].view(np.int16).copy()).view(torch.bfloat16).view(w.shape))
            at += w.numel()

    def program(self, stored, s, zero):
        area = self.rows * self.columns

        def read(s, state, block):
            block, digest = supplied.read(*block, s)
            return state, (frontend.scan(lambda _, w: ((), gate("to32", w)), (), block)[1], digest)
        made = scan_with(read, s, (), stored)[1]
        out = Places(pack(made).runs).reshape(len(stored), -1)
        words, tensors, at = out[:, :area].reshape(-1), {}, 0
        for name, m in self.sites:
            tensors[f"{name}.weight"], at = words[at:at + m.weight.numel()], at + m.weight.numel()
        return tensors, out[:, area:].reshape(-1)


A, C, BASE = 25173, 13849, 0x3F80  # a generator of 16-bit words, and the bfloat16 one
ROW = 64


def noise(salt, n):
    """Float32 noise from -1/2 to 1/2, from a 16-bit salt."""
    out = np.empty(n, np.uint32)
    for i in range(n):
        salt = (salt * A + C) % (1 << 16)
        out[i] = BASE + -(-salt // 512) << 16
    return out.view(np.float32) - np.float32(1.5)


def in_order(a, b):
    """Rows times columns in float32: each sum starts at zero and runs from the first entry."""
    out = np.zeros((len(a), b.shape[1]), np.float32)
    for i in range(len(b)):
        out = out + a[:, i:i + 1] * b[i]
    return out


def product(x, weight, left, right):
    """The masked product and the word it is checked by, as the constructions' `masked` has them. `weight` and `right`
    are held as vLLM holds them, a row for each output."""
    x, b, l, r = (t.detach().float().numpy() for t in (x, weight.t(), left[None], right.t()))
    masked = b + r
    checked = in_order(x + l, masked)
    return torch.from_numpy(checked - (in_order(x, r) + in_order(l, masked))), torch.from_numpy(checked)


@torch.library.custom_op("verity::forced_matmul", mutates_args=())
def forced_matmul(x: torch.Tensor, weight: torch.Tensor, left: torch.Tensor, right: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    y, checked = product(x, weight, left, right)
    return y.to(x.dtype), checked


@forced_matmul.register_fake
def _(x, weight, left, right):
    return x.new_empty(len(x), len(weight)), x.new_empty(len(x), len(weight), dtype=torch.float32)


def in_program(t, node, x, weight, left, right):
    """`forced_matmul` in a program: the constructions' own, for each row."""
    (n, k), rows = weight.at.shape, []
    turned = [t.one(w.at.transpose((1, 0))) for w in (right, weight)]
    for i in range(x.at.shape[0]):
        rows.append(from_torch.located(supplied.multiply(t.one(left.at), turned[0], t.one(x.at[i]), turned[1])))
    both = places.concat(rows).reshape(-1, 2, n)
    return [Tensor(both[:, 0]), Tensor(both[:, 1])]


from_torch.SUPPLIED["verity.forced_matmul.default"] = in_program


class ForcedMatmul:
    """Each layer multiplies masked operands and takes the masks off again. It answers with the masked product."""
    name, challenge, stored, answers = "forced matmul", 1, (), 0  # its answers come from the layers, token by token
    numbers = np.empty(0, np.uint32)

    def attach(self, sites):
        from . import fixed_order
        self.sites, self.seen = sites, None

        def kernel(name, m):
            def linear(x, weight, bias):
                if self.seen is not None:
                    self.seen.append((name, x.clone(), weight.clone(), m.verity_left.clone(), m.verity_right.clone()))
                y, checked = forced_matmul(x, weight, m.verity_left, m.verity_right)
                fixed_order.ANSWERS.append(checked)
                return y if bias is None else y + bias
            return linear
        for name, m in sites:
            n, k = m.weight.shape
            m.register_buffer("verity_left", torch.zeros(k))
            m.register_buffer("verity_right", torch.zeros(n, k))
            m.cpu_linear = kernel(name, m)
        self.total = sum(math.prod(t.shape) for _, m in sites for t in (m.verity_left, m.verity_right))

    def begin(self, salt):
        made, at = torch.from_numpy(noise(*salt, self.total)), 0
        for _, m in self.sites:
            for t in (m.verity_left, m.verity_right):
                t.copy_(made[at:at + t.numel()].view(t.shape))
                at += t.numel()
        return []

    def part(self, seen):
        """One multiply: its inputs and outputs, in its program's order."""
        _, x, weight, left, right = seen
        assert len(x) == 1
        flat = lambda *ts: [b for t in ts for b in from_torch.bits(t).tolist()]
        return flat(left, right.t(), x, weight.t()), flat(*product(x, weight, left, right))

    def answer(self, seen, k, said):
        """Call k's masked product, among a token's. `seen` are the token's calls, in the order the layers run."""
        at = sum(len(weight) for _, _, weight, *_ in seen[:k])
        return said[at:at + len(seen[k][2])]

    def end(self):
        pass

    def program(self, stored, salt, zero):
        def one(shared, word, _):
            a, c, base, middle = shared
            word = gate("add16", gate("mul16", word, a), c)
            return word, gate("fsub", gate("to32", gate("add16", base, gate("ceilDiv", word, param=512))), middle)

        def row(shared, word, _):  # Lean looks up a long loop's values through every earlier step, so it is cut in rows
            return named("noise")(lambda shared, word: scan_with(one, shared, word, times(ROW)))(shared, word)
        times = lambda n: Array(n, ("record", tuple, ()), Wire(None, ()))
        shared = *(gate("const", param=v) for v in (A, C, BASE)), from_torch.const(1.5)
        made = Places(pack(scan_with(row, shared, salt[0], times(-(-self.total // ROW)))[1]).runs)
        tensors, at = {}, 0
        for name, m in self.sites:
            for part in ("verity_left", "verity_right"):
                n = getattr(m, part).numel()
                tensors[f"{name}.{part}"], at = made[at:at + n], at + n
        return tensors, made[:0]


class Accounted(from_torch.Model):
    """A traced model whose layers these protocols changed. Its weights are what is stored, and `begin` makes the
    tensors the trace reads from them and from the step's challenge."""
    def __init__(self, capacity, *traces, accounting):
        super().__init__(capacity, *traces)
        self.accounting, self.begun = accounting, size(self.weights)
        self.challenge = sum(p.challenge for p in accounting)
        self.answers, self.said = sum(p.answers for p in accounting), sum(map(self.size, self.answered))
        made = {f"model.{name}.{part}" for p in accounting for name, _ in p.sites
                for part in (("weight",) if p.stored else ("verity_left", "verity_right"))}
        self.sources = {}  # by place: the tensor's name if a protocol makes it, or none
        for t in (self.body, self.head):
            for n in t.names.keys() & self.at.keys():
                self.sources[self.at[n]] = t.names[n].removeprefix("model.") if t.names[n] in made else None
        self.kept = [t for t, name in zip(self.tables, self.in_place()) if name is None]
        self.weights = "record", tuple, (array(sum(t.numel() for t in self.kept)), *(p.stored or array(0) for p in accounting))

    def in_place(self):
        return [name for _, name in sorted(self.sources.items())]

    @property
    def numbers(self):
        return np.concatenate([*map(from_torch.bits, self.kept), *(p.numbers for p in self.accounting)])

    def begin(self, stored, challenge, zero):
        (kept, *stored), made, answers, at = stored, {}, [], 0
        for p, own in zip(self.accounting, stored):
            tensors, answer = p.program(own, challenge[at:at + p.challenge], zero)
            made, at = made | tensors, at + p.challenge
            answers.append(answer.runs())
        parts, at = [], 0
        for name, t in zip(self.in_place(), self.tables, strict=True):
            if name is None:
                parts.append(kept[at:at + t.numel()].wires.runs)
                at += t.numel()
            else:
                parts.append(made[name].runs())
        wires = lambda parts: Wire(frontend.here(), tuple(r for p in parts for r in p))
        return Array(self.begun, 1, wires(parts)), Array(self.answers, 1, wires(answers))
