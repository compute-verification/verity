"""The price table, counted again from the saved circuits."""

import unittest

from verity_program import gates, kernels
from verity_program.count import measure


class Prices(unittest.TestCase):
    def test_circuits(self):
        for op, (name, price) in gates.PRICES.items():
            if name:
                with self.subTest(op=op):
                    tags, defs = kernels.load(name)
                    family = gates.bits()
                    family.tags = tags
                    found, _ = measure(family, defs)
                    self.assertEqual(sum(n for g, n in found.items() if g not in ("zero", "one")), price)


if __name__ == "__main__":
    unittest.main()
