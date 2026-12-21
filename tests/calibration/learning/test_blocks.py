"""Independent checks of the regular-grid search and the partial sum witness."""

import itertools
import unittest
from fractions import Fraction
from functools import lru_cache
from math import ceil

from learning import compiler
from learning.witnesses.blocks import cover, decode_first, encode_first, verify


def brute(m, d, n, weight, c, k, compact):
    @lru_cache(None)
    def solve(first):
        if first == d:
            return 0
        best = float("inf")
        states = [0] if not first else ([25, 32] if compact and first == 1 else [32])
        for s in states:
            for r, b, l in itertools.product(
                range(1, m + 1), range(1, n + 1), range(1, d - first + 1)
            ):
                if (
                    l * (r * 16 + b * weight) + r * b * s > k
                    or r * b * (l * 20 + (17 if s == 25 else 0)) > c
                ):
                    continue
                best = min(best, ceil(m / r) * ceil(n / b) + solve(first + l))
        return best

    answer = solve(0)
    return None if answer == float("inf") else answer


class Blocks(unittest.TestCase):
    def test_against_enumeration(self):
        for dims in ((2, 1, 3), (3, 4, 2), (5, 6, 3)):
            for w, c, k in itertools.product(
                (0, 16), (20, 40, 120, 900), (48, 57, 64, 90, 160, 256)
            ):
                want = brute(*dims, w, c, k, True)
                if want is None:
                    with self.assertRaises(ValueError):
                        cover(dims, w, c, k, 20)
                    continue
                got = cover(dims, w, c, k, 20)
                self.assertEqual(got["blocks"], want)
                self.assertEqual(got["literal_blocks"], brute(*dims, w, c, k, False))

    def test_reference_matrix(self):
        parts = [(56, 36, 37, 0)] + [(49, 25, 29, 32)] * 165 + [(51, 24, 29, 32)]
        c, d, fma = 536_700_000_000_000, 8_192, 12_615
        dims = (4096, d, 8192)
        proof = verify(dims, 16, parts, c, 65_536, fma)
        self.assertEqual(proof["blocks"], 7_731_681)

        # The two cases in the full-price packing argument, rounded outwards.
        intercept = Fraction(3_567_328, 100)
        self.assertLessEqual(4 * Fraction(2048, 3) ** 3, intercept**2)
        self.assertLessEqual(Fraction(2048**2, 4 * 30), intercept)
        lower = c * (d - 30) / (fma * d * intercept)
        upper = Fraction(proof["blocks"] * c, fma * dims[0] * d * dims[2])
        self.assertEqual(lower // 1, 1_188_250)
        self.assertLessEqual(lower, upper)
        self.assertLess(upper / lower - 1, Fraction(71, 10_000))

    def test_cut_after_first(self):
        result = cover((1, 2, 1), 16, 37, 57, 20)
        self.assertEqual(result["blocks"], 2)
        self.assertIsNone(result["literal_blocks"])
        self.assertEqual(result["bits"], dict(weight=32, activation=32, accumulator=25))
        for parts in (
            [(1, 1, 1, 0)],
            [(1, 1, 1, 25), (1, 1, 1, 32)],
            [(2, 1, 1, 0), (1, 1, 1, 25)],
        ):
            with self.assertRaises(ValueError):
                verify((1, 3, 1), 16, parts, 1000, 1000, 20)
        for c, k in [(36, 57), (37, 56)]:
            with self.assertRaises(ValueError):
                verify((1, 2, 1), 16, result["parts"], c, k, 20)

    def test_first_sum_reference(self):
        compiler.imports()
        from verity.circuits.ops.fp32 import f32_fma_bits

        def test(a, b):
            value = f32_fma_bits(a << 16, b << 16, 0)
            payload = encode_first(value)
            self.assertLess(payload, 1 << 25)
            self.assertEqual(value, decode_first(payload))
            return value

        # Exhaust normal mantissa pairs, plus overflow, gradual underflow,
        # signed zero, infinities and NaNs with both signs.
        for a, b in itertools.product(range(128), repeat=2):
            test(0x3F80 + a, 0x3F80 + b)
        edges = (0, 1, 0x7F, 0x80, 0x3B80, 0x3F00, 0x3F80, 0x7F7F, 0x7F80, 0x7FC1)
        for a, b in itertools.product(edges, repeat=2):
            test(a, b)
            test(a | 0x8000, b)
        self.assertEqual(test(1, 0x3B80), 256)
        self.assertEqual(test(1, 0x3780), 1)
        # A later legal sum can have both a nonzero exponent and low bits.
        with self.assertRaises(ValueError):
            encode_first(f32_fma_bits(0x34000000, 0x3F800000, 0x3F800000))
