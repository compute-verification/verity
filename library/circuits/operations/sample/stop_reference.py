"""`StoppingRule_v1`'s and `StoppingCheck_v1`'s functions on i32 encodings."""
from __future__ import annotations

from collections.abc import Sequence

M32 = 0xFFFFFFFF
#: the finish codes
FINISH = {0: None, 1: "stop", 2: "length", 3: "model-length"}
#: the packed word holds n in its low N_BITS bits and the finish code in the three above
N_BITS = 13
#: the stop id read where a request has none: no token id, the i32 word -1
NOT_AN_ID = 0xFFFFFFFF


def _signed(x: int) -> int:
    x &= M32
    return x - (1 << 32) if x >> 31 else x


def stop_rule(ids: Sequence[int], max_tokens: int, stops: Sequence[int], prompt_length: int, model_length: int) -> tuple[int, int]:
    """(n, finish) over len(ids) ids."""
    T, stop_set, mt = len(ids), {x & M32 for x in stops}, _signed(max_tokens)
    room = _signed(model_length - prompt_length)
    cap = mt if mt <= room else room
    cap = 1 if cap <= 0 else cap
    s = next((i + 1 for i, x in enumerate(ids) if x & M32 in stop_set), T + 1)
    n = s if s <= cap else cap
    if not (1 <= mt and n <= T):
        return T, 0
    return n, 1 if s <= cap else 2 if mt <= n else 3


def stop_packed(ids: Sequence[int], max_tokens: int, stops: Sequence[int], prompt_length: int, model_length: int) -> int:
    """`stop_rule`'s (n, finish) as the word n + finish * 2^N_BITS."""
    n, finish = stop_rule(ids, max_tokens, stops, prompt_length, model_length)
    return n + (finish << N_BITS)


def stop_check(ids: Sequence[int], stops: tuple[int, ...], max_tokens: int, prompt_length: int, model_length: int,
               finish: int) -> int:
    return int(stop_rule(ids, max_tokens, stops or (NOT_AN_ID,), prompt_length, model_length) == (len(ids), finish))
