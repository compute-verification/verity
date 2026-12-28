"""Run with PYTHONPATH=calibration/learning and Python's standard library."""

import json
import subprocess
import sys
import tempfile
import unittest
from itertools import combinations, product
from pathlib import Path

from learning.local import (
    Leaf, blocks, evaluate, learn, majority, measure, number, optimum, programs,
)


def brute(length, options, c, k):
    costs = []
    for size in range(len(options) + 1):
        for parts in combinations(options, size):
            covered = 0
            for p in parts:
                if p.work <= c and (k is None or len(p.x) <= k):
                    covered |= p.mask
            if covered == (1 << length) - 1:
                costs.append(size if k is not None else sum(len(p.x) for p in parts))
    return min(costs, default=None)


class Local(unittest.TestCase):
    def test_lean_example(self):
        # Verity.Example.LocalComplexity.exact_costs
        f = {"0": Leaf(0, ((0, (0,)),)), "1": Leaf(1, ((1, (2,)),))}
        a, b = blocks(f, "01")
        self.assertEqual((a.x, a.work, b.x, b.work), ("0", 6, "11", 8))
        rows = list(measure("01", "pair", f, [8, 7], [2, 1]))
        self.assertEqual(
            [(r["total_bits"], r["blocks"]) for r in rows],
            [(3, 2), (3, None), (None, None), (None, None)],
        )
        self.assertEqual([number(i) for i in range(4)], ["0", "100", "110", "10100"])

    def test_all_labels(self):
        for labels in map("".join, product("01", repeat=6)):
            trace, task = learn(labels)
            expected = "".join(
                str(int(g.count("1") >= 2)) for g in (labels[:3], labels[3:])
            )
            self.assertEqual("".join(trace[i] for i in majority(2)[1]), expected)
            self.assertLessEqual(task["errors_after"], task["errors_before"])
            f = dict(programs(len(trace)))["replay"]
            a = next(blocks(f, trace))
            self.assertEqual((a.x, a.work, a.mask), ("0" + labels, 43, (1 << 20) - 1))

    def test_budget_and_corruption(self):
        trace, _ = learn("101")
        self.assertEqual(trace, "01101101101")
        f = dict(programs(11))["replay"]
        rows = list(measure(trace, "replay", f, [25, 26], [8, 3]))
        self.assertEqual(
            [(r["total_bits"], r["blocks"]) for r in rows],
            [(15, 2), (15, None), (4, 1), (4, None)],
        )
        for i in (0, 1, 5, 6, 7, 8, 9, 10):
            altered = trace[:i] + str(1 - int(trace[i])) + trace[i + 1 :]
            self.assertEqual(len(list(blocks(f, altered))), 2)

    def test_same_prediction_different_traces(self):
        # Reverse the two inversions. The OR of a and b is unchanged.
        other = ((2, 3), (3, 3), (2, 2), (6, 7), (4, 8), (5, 9))
        f = dict(programs(11))["replay"]
        for labels in map("".join, product("01", repeat=3)):
            a, _ = learn(labels)
            b = evaluate(labels, other)
            self.assertEqual(a[-1], b[-1])
            if labels == "101":
                self.assertEqual(b, "01101110101")
                rows = list(measure(b, "replay", f, [20, 26], iter([8])))
                self.assertEqual([(r["total_bits"], r["blocks"]) for r in rows],
                                 [(15, 2), (15, 2)])

    def test_overlap(self):
        # Only an overlapping cover works. The first leaf reuses one bit
        # over two separated spans. The other computes a NAND.
        f = {
            "0": Leaf(1, ((0, (2,)), (2, (2,)))),
            "1": Leaf(1, ((1, (3, 2)),), ((2, 2),)),
        }
        options = list(blocks(f, "101"))
        self.assertEqual([b.mask for b in options], [5, 6])
        self.assertEqual(optimum(3, options, 20)[0], 4)
        self.assertEqual(optimum(3, options, 20, 2)[0], 2)
        self.assertIsNone(optimum(3, options, 20, 1))

    def test_against_enumeration(self):
        for bits in product("01", repeat=4):
            for _, f in programs(4):
                options = list(blocks(f, "".join(bits)))
                for c, k in product((0, 10, 12, 20), (None, 0, 4, 7)):
                    best = optimum(4, options, c, k)
                    self.assertEqual(best[0] if best else None, brute(4, options, c, k))

    def test_edges(self):
        for labels in ("", "10", "012"):
            with self.assertRaises(ValueError):
                learn(labels)
        for invalid in ((0,), (0, 1, 0), (1, 2)):
            with self.assertRaises(ValueError):
                evaluate("", [invalid])
        self.assertEqual(optimum(0, [], 0, 0), (0, ()))
        constant = list(blocks({"": Leaf(0, ((0, (1,)),))}, "1"))
        self.assertEqual(optimum(1, constant, 5, 0)[0], 1)
        self.assertEqual(optimum(1, constant, 5)[0], 0)
        leaf = Leaf(1, ((0, (2,)),))
        with self.assertRaises(ValueError):
            list(blocks({"0": leaf, "01": leaf}, "1"))
        for spans in (((0, (2,)), (1, (2,))), ((0, (3,)),), ((0, (1,)),)):
            with self.assertRaises(ValueError):
                Leaf(1, spans)

    def test_cli(self):
        runner = Path(__file__).resolve().parents[3] / "calibration/learning/run.py"
        cmd = [sys.executable, "-B", "-S", str(runner), "local"]
        rows = [json.loads(line) for line in subprocess.check_output(cmd).splitlines()]
        self.assertEqual(len(rows), 6)
        self.assertEqual(rows[-1]["total_bits"], 4)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace"
            path.write_text("000000000")
            args = [*cmd, "--trace", str(path), "--program", "repeat", "--c", "19"]
            row = json.loads(subprocess.check_output([*args, "--length", "9"]))
            self.assertEqual((row["total_bits"], row["blocks"]), (3, 1))
            for suffix in ([], ["--length", "8"]):
                r = subprocess.run(args + suffix, capture_output=True)
                self.assertEqual(r.returncode, 2)
