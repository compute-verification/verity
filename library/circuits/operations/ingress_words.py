"""The request body the network attester attests, parsed on words to the prompt's token ids and ``max_tokens``.

The body is one OpenAI completions request with the prompt as token ids: compact JSON in a fixed key order, every integer
right-aligned in a fixed-width field of leading spaces, then spaces to a whole number of `BLOCK`-byte SHA-512 blocks:

    {"model":"<MODEL>","prompt":[<id>,<id>,...],"max_tokens":<m>,"temperature":0,"stream":true}<spaces>

An id's field is `id_width(V)` characters and ``max_tokens``' is `MAX_TOKENS_WIDTH`, so the layout is a function of
(MODEL, LP, V) alone, never of the prompt's digits.

    IngressPrompt_v1{MODEL, LP, V}   (body: length(MODEL, LP, V) u8) -> (ok: bit, ids: LP i32, max_tokens: i32)

``ok`` is 1 exactly when the body is in the schema: each literal byte is the layout's, the padding's included; each field is
spaces then decimal digits, at least one digit and no leading zero; each id is below V and ``max_tokens`` is at least 1. A
field's value is the sum of its characters' low nibbles at their decimal places, on any body.
"""
from __future__ import annotations

from verity.circuits.ops.prims import const
from verity.circuits.ops.scalar import BitAnd, BitNot, I32Add, I32Le, SelectI32
from verity.circuits.refs import Coll, concat
from verity.circuits.types import Array, Tuple, Value

from operations.math.words import BIT, I32
from operations.select.gather_words import bit_at
from operations.unregistered import composite

__all__ = ["BLOCK", "MAX_TOKENS_WIDTH", "IngressPrompt", "encode", "id_width", "layout", "length"]

MAX_TOKENS_WIDTH = 6
#: one SHA-512 block in bytes
BLOCK = 128
U8 = Value(8)


def id_width(V: int) -> int:
    return len(str(V - 1))


def _refuse(S: dict) -> str | None:
    """A binding the schema has no layout for: a model name that is not a JSON string's bytes as they are, no prompt, or a
    vocabulary of fewer than 2 ids or over 2^31."""
    model, lp, v = S.get("MODEL", "m"), S.get("LP", 1), S.get("V", 2)
    if not (isinstance(model, str) and model and all(0x20 <= ord(c) < 0x7F and c not in '"\\' for c in model)):
        return f"MODEL must be printable ASCII without '\"' or '\\\\' (got {model!r})"
    if not (type(lp) is int and lp >= 1):
        return f"LP must be at least 1 (got {lp!r})"
    if not (type(v) is int and 2 <= v <= 1 << 31):
        return f"V must be in [2, 2^31] (got {v!r})"
    return None


def length(MODEL: str, LP: int, V: int) -> int:
    """The body's length in bytes, its padding included."""
    fixed = len(f'{{"model":"{MODEL}","prompt":[],"max_tokens":,"temperature":0,"stream":true}}') + MAX_TOKENS_WIDTH
    return -(-(fixed + max(LP * (id_width(V) + 1) - 1, 0)) // BLOCK) * BLOCK


def layout(MODEL: str, LP: int, V: int) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """(the literal bytes as (offset, byte), the fields as (offset, width): the LP ids, then max_tokens)."""
    literals: list[tuple[int, int]] = []
    fields: list[tuple[int, int]] = []
    n = 0

    def literal(text: str) -> None:
        nonlocal n
        literals.extend((n + i, b) for i, b in enumerate(text.encode()))
        n += len(text)

    def field(width: int) -> None:
        nonlocal n
        fields.append((n, width))
        n += width

    literal(f'{{"model":"{MODEL}","prompt":[')
    for i in range(LP):
        if i:
            literal(",")
        field(id_width(V))
    literal('],"max_tokens":')
    field(MAX_TOKENS_WIDTH)
    literal(',"temperature":0,"stream":true}')
    literal(" " * (-n % BLOCK))
    return literals, fields


def encode(MODEL: str, ids, max_tokens: int, V: int) -> bytes:
    """A request's body."""
    if why := _refuse({"MODEL": MODEL, "LP": len(ids), "V": V}):
        raise ValueError(f"ingress v0: {why}")
    if not all(0 <= int(t) < V for t in ids) or not 1 <= max_tokens < 10 ** MAX_TOKENS_WIDTH:
        raise ValueError(f"ingress v0: ids must be in [0, {V}) and max_tokens in [1, 10^{MAX_TOKENS_WIDTH})")
    w = id_width(V)
    body = (f'{{"model":"{MODEL}","prompt":[' + ",".join(f"{int(t):>{w}}" for t in ids)
            + f'],"max_tokens":{max_tokens:>{MAX_TOKENS_WIDTH}},"temperature":0,"stream":true}}').encode()
    return body + b" " * (-len(body) % BLOCK)


class _Words:
    """The body's steps as Calls, each constant word called once."""

    def __init__(self, B):
        self.B, self._constants = B, {}

    def word(self, value: int) -> Coll:
        if value not in self._constants:
            self._constants[value] = self.B.call(const(32, value))
        return self._constants[value]

    def bits(self, byte: Coll) -> list[Coll]:
        return [self.B.call(bit_at(8), byte, self.word(i)) for i in range(8)]

    def no(self, a: Coll) -> Coll:
        return self.B.call(BitNot, a)

    def both(self, a: Coll, b: Coll) -> Coll:
        return self.B.call(BitAnd, a, b)

    def every(self, bits: list[Coll]) -> Coll:
        acc = bits[0]
        for b in bits[1:]:
            acc = self.both(acc, b)
        return acc

    def at_most(self, a: Coll, b: Coll) -> Coll:
        return self.B.call(I32Le, a, b)


def _field(o: _Words, chars: list[Coll]) -> tuple[list[Coll], Coll]:
    """A field's checks (each character a space or a digit, the spaces leading, the last a digit, no leading zero) and its
    value."""
    w = len(chars)
    bits = [o.bits(c) for c in chars]
    space, digit, zero = [], [], []
    for b in bits:
        nb = [o.no(x) for x in b]
        high = o.every([nb[7], nb[6], b[5], b[4]])
        space.append(o.every([nb[7], nb[6], b[5], nb[4], nb[3], nb[2], nb[1], nb[0]]))
        digit.append(o.both(high, o.no(o.both(b[3], o.no(o.both(nb[2], nb[1]))))))
        zero.append(o.every([high, nb[3], nb[2], nb[1], nb[0]]))
    checks = [o.no(o.both(o.no(space[k]), o.no(digit[k]))) for k in range(w)] + [o.no(space[-1])]
    checks += [o.no(o.both(space[k], o.no(space[k - 1]))) for k in range(1, w)]
    checks += [o.no(zero[k] if k == 0 else o.both(zero[k], space[k - 1])) for k in range(w - 1)]
    value = None
    for k, b in enumerate(bits):
        for j in range(4):
            term = o.B.call(SelectI32, b[j], o.word((1 << j) * 10 ** (w - 1 - k)), o.word(0))
            value = term if value is None else o.B.call(I32Add, value, term)
    return checks, value


def _signature(S):
    return (("body", Array(length(S.MODEL, S.LP, S.V), U8)),), Tuple(BIT, Array(S.LP, I32), I32)


@composite("IngressPrompt", 1, ["MODEL", "LP", "V"], _signature, conformance="exact-model-tested", refuse=_refuse)
def IngressPrompt(B, S, body):
    o = _Words(B)
    literals, fields = layout(S.MODEL, S.LP, S.V)
    checks = []
    for offset, byte in literals:
        checks.append(o.every([b if byte >> i & 1 else o.no(b) for i, b in enumerate(o.bits(body[offset]))]))
    values = []
    for offset, width in fields:
        field_checks, value = _field(o, [body[i] for i in range(offset, offset + width)])
        checks += field_checks
        values.append(value)
    checks += [o.at_most(v, o.word(S.V - 1)) for v in values[:-1]] + [o.at_most(o.word(1), values[-1])]
    ok = o.every(checks)
    return Coll(_signature(S)[1], concat([ok.refs, *[v.refs for v in values]]))
