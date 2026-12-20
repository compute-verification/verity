"""Reference training and structural witnesses, without a corpus dependency."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from calibration.learning.learning import corpus
from calibration.learning.learning.conjectures import operands, replay, tiles
from calibration.learning.learning.experiments import transformer as tr


class Transformer(unittest.TestCase):
    def test_causality_and_sgd(self):
        params = tr.initial(45, 4)
        x = torch.arange(4)
        y = x + 1
        torch.testing.assert_close(
            tr.predict(params, x)[:3], tr.predict(params, x % 3)[:3]
        )
        updated, _, _ = tr.step(params, x, y)
        eager = [p.clone().requires_grad_() for p in params]
        opt = torch.optim.SGD(eager, lr=0.125)
        tr.loss(eager, x, y).backward()
        opt.step()
        self.assertEqual(len(updated), 39)
        torch.testing.assert_close(list(updated), eager)
        self.assertTrue(
            all(torch.any(a != b) for a, b in zip(params, updated, strict=True))
        )

    def test_tile_budget(self):
        # A 4x4 product at rank 1 needs eight inputs. Each 2x2 needs four.
        m = dict(context=1, per_weight=100, groups=[dict(rows=4, cols=4)])
        self.assertEqual(tiles.search(m, 1600, 32), (8, [[4, 4]]))
        self.assertEqual(tiles.search(m, 1599, 32)[0], 12)
        self.assertEqual(tiles.search(m, 400, 32)[0], 16)
        self.assertEqual(tiles.search(m, 1600, 16)[0], 16)
        with self.assertRaises(ValueError):
            tiles.search(m, 400, 0)

    def test_arithmetic_control(self):
        m = dict(
            context=2, words=8, fma=10, per_weight=100, groups=[dict(rows=4, cols=2)]
        )
        for c, s, expected in [(9, 32, 1), (10, 32, 0.5), (10, 16, 0.75), (10, 0, 1)]:
            self.assertEqual(operands.search(m, c, (32, 32, s))["combined"], expected)
        # At most four free zeros. Five MACs need >=3 W, >=3 A and >=1 S.
        self.assertEqual(operands.affordable(4, 2, 2, (24, 16, 8), 127), 4)
        self.assertEqual(operands.affordable(4, 2, 2, (24, 16, 8), 128), 5)

    def test_replay_exhaustive(self):
        # One position, width two. Supply 16 weights and two input words.
        # Enumerate all 18 remaining producer choices, including unrequested
        # dot outputs that may themselves be supplied instead of replayed.
        profile = dict(depth=1, context=1, width=2, fma=3, mul=2)
        costs = []
        parents = []
        requested = set()

        def op(cost, *args, request=True):
            i = len(costs)
            costs.append(cost)
            parents.append(set(args))
            if request:
                requested.add(i)
            return i

        hidden = []
        for _ in range(4):
            dot = op(3, op(3), request=False)
            hidden.append(op(2, dot))
        for _ in range(2):
            acc = op(3, hidden[0])
            for x in hidden[1:3]:
                acc = op(3, x, acc)
        best = [len(requested)] * (sum(costs) + 1)

        def visit(i, spent, needed):
            if i < 0:
                best[spent] = min(best[spent], len(needed))
                return
            visit(i - 1, spent, needed)
            visit(i - 1, spent + costs[i], (needed - {i}) | parents[i])

        visit(len(costs) - 1, 0, requested)
        for c in range(len(best)):
            self.assertEqual(
                replay.demand(profile, c)["supplied"], 18 + min(best[: c + 1])
            )

    def test_saved_transformer(self):
        from calibration.learning.learning import compiler

        compiler.imports()
        from verity.circuits.layout import Circuit

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            text = torch.arange(256, dtype=torch.uint8).repeat(17)
            with patch.object(torch, "randint", return_value=torch.tensor([7])):
                tr.run(text, text, root, seeds=[8101], contexts=(2,))
            row = json.loads((root / "evaluations.jsonl").read_text())
            self.assertTrue(row["ok"])
            self.assertGreater(row["changed"], 0)
            self.assertEqual(row["success"], row["gain"] >= row["target"])
            raw = corpus.read_bytes(root, "circuits", row["circuit"])
            with (
                patch.object(
                    Circuit, "gates", side_effect=AssertionError("enumeration")
                ),
                patch.object(
                    Circuit, "root_outputs", side_effect=AssertionError("outputs")
                ),
            ):
                m = tiles.extract(raw, 6, 8, 2, replay=True)
            profile = m["replay"]
            self.assertEqual(replay.demand(profile, 0)["supplied"], 768)
            end = 464 * profile["fma"] + 32 * (profile["fma"] + profile["mul"])
            self.assertEqual(replay.demand(profile, end - 1)["supplied"], 273)
            self.assertEqual(replay.demand(profile, end)["supplied"], 272)
            self.assertGreater(replay.demand(profile, end, 6)["supplied"], 6 * 272)
            self.assertEqual(replay.demand(profile, 6 * end, 6)["supplied"], 6 * 272)
            cost = end + 256 * m["per_weight"]
            self.assertEqual(
                replay.gradient_witness(m, cost), dict(gates=cost, bits=112 * 32)
            )
            self.assertEqual(replay.gradient_witness(m, cost - 1)["bits"], 113 * 32)
            self.assertIsNone(replay.gradient_witness(m, 0))
            self.assertEqual(m["boolean"], row["boolean"])
            self.assertEqual(m["words"], 5120)
            self.assertEqual(m["uses"], 10240)
            self.assertEqual(m["groups"][0]["cols"], 24)
            self.assertEqual(m["free_uses"], 20480)
            self.assertEqual(m["all_fmas"], 43660)
            self.assertEqual(tiles.search(m, 4_000_000, 32)[0], 2464)
            self.assertEqual(tiles.search(m, 4_000_000, 31)[0] < 2560, True)
            self.assertGreaterEqual(tiles.search(m, 4_000_000, 30)[0], 2560)

            for c in tiles.BUDGETS:
                base = operands.search(m, c, (24, 0, 0))
                self.assertEqual(
                    base["combined"], tiles.search(m, c, 24)[0] / m["words"]
                )
                joint = operands.search(m, c, (24, 16, 8))
                self.assertLessEqual(
                    joint["combined"], min(base["combined"], joint["arithmetic"])
                )
            self.assertEqual(
                operands.search(m, 16000000, (24, 16, 8))["combined"], 4068 / 10240
            )
