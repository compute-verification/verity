"""`int`'s reference in numpy: each routine on arrays of unsigned words (a bit is a word of width 1), at its statics."""
from __future__ import annotations

from fractions import Fraction

import numpy as np

from operations.math.float_reference import f32_round


def _u(x) -> np.ndarray:
    return np.asarray(x, dtype=np.uint64)


def _mask(w: int) -> np.uint64:
    return np.uint64((1 << w) - 1)


def _signed(x: np.ndarray, w: int) -> list[int]:
    return [int(v) - (1 << w) if int(v) >> (w - 1) & 1 else int(v) for v in x]


def _words(vals, w: int) -> np.ndarray:
    return np.array([v & ((1 << w) - 1) for v in vals], dtype=np.uint64)


def _divide(a, b, w: int) -> tuple[np.ndarray, np.ndarray]:
    q, r = [], []
    for x, y in zip(_signed(_u(a), w), _signed(_u(b), w)):
        if y == 0:
            q.append(-1)
            r.append(x)
            continue
        t = abs(x) // abs(y)
        q.append(t if (x < 0) == (y < 0) else -t)
        r.append(x - q[-1] * y)
    return _words(q, w), _words(r, w)


def _shift_left(a, b, w: int) -> np.ndarray:
    return _words([int(x) << s if 0 <= s < w else 0 for x, s in zip(_u(a), _signed(_u(b), w))], w)


def _shift_right(a, b, w: int) -> np.ndarray:
    return _words([x >> (s if 0 <= s < w else w - 1) for x, s in zip(_signed(_u(a), w), _signed(_u(b), w))], w)


def _to_f32(a, w: int) -> np.ndarray:
    return np.array([f32_round(Fraction(v)) for v in _signed(_u(a), w)], dtype=np.uint64)


def _narrow(t, frm: int, to: int) -> np.ndarray:
    return _words([v if -(1 << to - 1) <= v < 1 << to - 1 else 1 << to - 1 for v in _signed(_u(t), frm)], to)


def _table_index(d, a) -> np.ndarray:
    return np.array([min(255, (max(x, 0) * int(y)) >> 32) for x, y in zip(_signed(_u(d), 32), _u(a))], dtype=np.uint64)


#: each routine at its statics, on word arrays
ROUTINES = {
    "BitwiseXor": lambda S, a, b: _u(a) ^ _u(b),
    "BitwiseXor3": lambda S, a, b, c: _u(a) ^ _u(b) ^ _u(c),
    "BitwiseAnd": lambda S, a, b: _u(a) & _u(b),
    "BitwiseSelect": lambda S, c, a, b: np.where(_u(c) & 1, _u(a), _u(b)),
    "IntegerAdd": lambda S, a, b: (_u(a) + _u(b)) & _mask(S.width),
    "IntegerSubtract": lambda S, a, b: (_u(a) - _u(b)) & _mask(S.width),
    "IntegerMultiply": lambda S, a, b: _words([int(x) * int(y) for x, y in zip(_u(a), _u(b))], S.width),
    "SignedDivide": lambda S, a, b: _divide(a, b, S.width)[0],
    "SignedRemainder": lambda S, a, b: _divide(a, b, S.width)[1],
    "SignedLessOrEqual": lambda S, a, b: np.array([x <= y for x, y in zip(_signed(_u(a), S.width), _signed(_u(b), S.width))],
                                                  np.uint64),
    "UnsignedGreaterOrEqual": lambda S, a, b: (_u(a) >= _u(b)).astype(np.uint64),
    "ShiftLeft": lambda S, a, b: _shift_left(a, b, S.width),
    "ArithmeticShiftRight": lambda S, a, b: _shift_right(a, b, S.width),
    "SignedToF32": lambda S, a: _to_f32(a, S.width),
    "ZeroExtend": lambda S, t: _u(t),
    "Truncate": lambda S, t: _u(t) & _mask(S.out_width),
    "SignedNarrow": lambda S, t: _narrow(t, S.width, S.out_width),
    "PackBytes": lambda S, a, b, c, d: _u(a) | _u(b) << np.uint64(8) | _u(c) << np.uint64(16) | _u(d) << np.uint64(24),
    "TableIndex": lambda S, d, a: _table_index(d, a),
}
