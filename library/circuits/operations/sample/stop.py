"""Where a request's output stops and why, from the ids it emitted: its length and finish code computed on gates, so neither
is advice.

    StoppingRule_v1{length, stop_count, output}
        (ids: length i32, max_tokens: i32, stops: stop_count i32, prompt_length: i32, model_length: i32)
            output "pair":   -> (n: i32, finish: i32)
            output "packed": -> u16, n + finish * 8192 (length below 8192)

The output stops at the first n, 1 to ``length``, at which ``ids[n - 1]`` is a stop id (finish 1), else n reaches
``max_tokens`` (finish 2), else ``prompt_length + n`` reaches ``model_length`` (finish 3); with none, n is ``length`` and
finish 0. ``max_tokens`` below 1 never stops. The comparisons are signed i32 and ``model_length - prompt_length`` wraps, so
the function is total; `stop_reference` is it. A repeated stop id changes nothing, so a smaller set fills ``stop_count`` by
repeating one.

    StoppingCheck_v1{length, stops, max_tokens, prompt_length, model_length, finish}  (ids: length i32) -> bit

is 1 exactly when `StoppingRule_v1` over ``ids`` and the constants gives (``length``, ``finish``). With no stop ids it reads the
one word `NOT_AN_ID`."""
from __future__ import annotations

from verity.circuits import boolean as BL
from verity.circuits.boolean.forms import NOT, OR, add, and_reduce, const_bits, mux, sub
from verity.circuits.ops.boolean.elementwise import specialized
from verity.circuits.types import Array, Tuple

from operations.sample.stop_reference import FINISH, N_BITS, NOT_AN_ID

__all__ = ["OUTPUTS", "StoppingCheck", "StoppingRule", "launch"]

I32 = Array(32, BL.BIT)
U16 = Array(16, BL.BIT)
#: the outputs: the pair (n, finish), or the one word n + finish * 2^N_BITS
OUTPUTS = ("pair", "packed")


def _less_equal(C, a, b):
    """Signed a <= b: not b < a, the borrow of (b ^ 2^31) - (a ^ 2^31)."""
    flip = lambda x: list(x[:31]) + [NOT(x[31])]  # noqa: E731
    return NOT(sub(C, flip(b), flip(a), 32)[1])


def _word(v: int):
    return const_bits(v, 32)


def rule(C, length: int, ids, max_tokens, stops, prompt_length, model_length):
    """(n, finish): the first stop id by one select a position from the last down (length + 1 when none), and the length
    caps without a compare a position: the first length reaching both caps is ``min(max_tokens, model_length -
    prompt_length)``, at least 1."""
    room = sub(C, model_length, prompt_length, 32)[0]
    most = mux(C, _less_equal(C, max_tokens, room), max_tokens, room)
    cap = mux(C, _less_equal(C, most, _word(0)), _word(1), most)
    first = _word(length + 1)
    for i in reversed(range(length)):
        hit = and_reduce(C, [NOT(x ^ y) for x, y in zip(ids[i], stops[0])])
        for s in stops[1:]:
            hit = OR(C, hit, and_reduce(C, [NOT(x ^ y) for x, y in zip(ids[i], s)]))
        first = mux(C, hit, _word(i + 1), first)
    stopped = _less_equal(C, first, cap)
    n = mux(C, stopped, first, cap)
    done = C.AND(_less_equal(C, _word(1), max_tokens), _less_equal(C, n, _word(length)))
    finish = mux(C, stopped, _word(1), mux(C, _less_equal(C, max_tokens, n), _word(2), _word(3)))
    return mux(C, done, n, _word(length)), mux(C, done, finish, _word(0))


def _doubled(C, w, k: int):
    for _ in range(k):
        w = add(C, w, w, width=32)
    return w


def _signature(S):
    if S.output not in OUTPUTS:
        raise ValueError(f"StoppingRule: output is one of {OUTPUTS} (got {S.output!r})")
    if not (type(S.length) is int and 1 <= S.length < (1 << 31) - 1 and type(S.stop_count) is int and 1 <= S.stop_count < 1 << 16):
        raise ValueError(f"StoppingRule: length in [1, 2^31 - 1) and stop_count in [1, 2^16) (got {S.length!r}, {S.stop_count!r})")
    if S.output == "packed" and S.length >> N_BITS:
        raise ValueError(f"StoppingRule: packed holds n in {N_BITS} bits, so length is at most {(1 << N_BITS) - 1} (got {S.length})")
    ins = (("ids", Array(S.length, I32)), ("max_tokens", I32), ("stops", Array(S.stop_count, I32)), ("prompt_length", I32),
           ("model_length", I32))
    return ins, (Tuple(I32, I32) if S.output == "pair" else U16)


def _build(S):
    return lambda C, *x: _rule(C, S, *x)


def _rule(C, S, *x):
    T, K = S.length, S.stop_count
    n, finish = rule(C, T, list(x[:T]), x[T], list(x[T + 1:T + 1 + K]), x[T + 1 + K], x[T + 2 + K])
    if S.output == "pair":
        return [n, finish]
    return [_doubled(C, add(C, n, _doubled(C, finish, N_BITS), width=32), 16)[16:]]


StoppingRule = specialized("StoppingRule", 1, ("length", "stop_count", "output"), _build, _signature,
                           doc="A request's stop length and finish code from its first ``length`` ids (the module docstring).",
                conformance="model-untested: read from vLLM d9105ea8's check_stop; no capture of vLLM's finish yet")


def _check_signature(S):
    stops, consts = S.stops, (S.max_tokens, S.prompt_length, S.model_length)
    if not (type(S.length) is int and 1 <= S.length < (1 << 31) - 1 and isinstance(stops, tuple) and len(stops) < 1 << 16
            and all(type(s) is int and 0 <= s < 1 << 32 for s in stops) and list(stops) == sorted(set(stops))
            and all(type(c) is int and 0 <= c < 1 << 31 for c in consts) and S.finish in FINISH and (S.finish != 1 or stops)):
        raise ValueError(f"StoppingCheck: length in [1, 2^31 - 1), stops increasing u32 ids, the constants in [0, 2^31), finish one "
                         f"of {sorted(FINISH)} and 1 only with a stop id (got {S})")
    return (("ids", Array(S.length, I32)),), Array(1, BL.BIT)


def _check(S):
    return lambda C, *ids: _checked(C, S, ids)


def _checked(C, S, ids):
    stops = S.stops or (NOT_AN_ID,)
    n, finish = rule(C, S.length, list(ids), _word(S.max_tokens), [_word(s) for s in stops], _word(S.prompt_length),
                     _word(S.model_length))
    return [C.AND(and_reduce(C, [NOT(x ^ y) for x, y in zip(n, _word(S.length))]),
                  and_reduce(C, [NOT(x ^ y) for x, y in zip(finish, _word(S.finish))]))]


StoppingCheck = specialized("StoppingCheck", 1, ("length", "stops", "max_tokens", "prompt_length", "model_length", "finish"),
                            _check, _check_signature,
                            doc="1 exactly when `StoppingRule_v1` over ``ids`` and the statics' constants gives (length, finish).",
                 conformance="model-untested: StoppingRule_v1's (n, finish) against the Program's output count")


def launch(length: int, stop_ids, packed: bool = False) -> dict:
    """`StoppingRule_v1`'s statics for a request's first ``length`` ids and its stop ids (none: the one word `NOT_AN_ID`)."""
    return dict(length=length, stop_count=max(1, len(set(stop_ids))), output="packed" if packed else "pair")
