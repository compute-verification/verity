"""The price table, counted again from the shared circuits."""

import unittest

from op_circuits.registry import prims, ref_prims
from verity_program.gates import PRICES

from verity.circuits import Program, bind, codec, count
from verity.circuits.defs import CompositeDefinition
from verity.circuits.ops import scalar


def gates(primitive):
    params, result = primitive.signature()
    names = tuple((f"x{i}", t) for i, (_, t) in enumerate(params))
    alone = CompositeDefinition(
        "Alone",
        1,
        (),
        lambda _: (names, result),
        lambda b, _, *args: b.call(primitive, *args),
        register=False,
    )
    return count.count(Program(bind(alone)))[codec.descriptor_id(primitive)].gates


class Prices(unittest.TestCase):
    def test_library(self):
        library = {}
        for module in (prims, ref_prims, scalar):
            for x in vars(module).values():
                if hasattr(x, "evaluate") and hasattr(x, "id"):
                    library[x.id] = x
        for op, (name, price) in PRICES.items():
            if name and name != op:
                with self.subTest(op=op):
                    self.assertEqual(gates(library[name]), price)


if __name__ == "__main__":
    unittest.main()
