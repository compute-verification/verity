import json
import unittest
from tempfile import TemporaryDirectory

import torch
from learning.experiments.atlas import RECIPES, example
from learning.programs.steps import SGD, AdamW, Muon, training_step
from learning.structure import analyze, glue
from learning.trace import capture


class Structure(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(12)

    def test_optimizer_state(self):
        for rule, reference in (
            (
                SGD(),
                lambda ps: torch.optim.SGD(
                    ps, lr=0.001, momentum=0.9, nesterov=True, weight_decay=0.01
                ),
            ),
            (AdamW(), lambda ps: torch.optim.AdamW(ps, lr=0.001, betas=(0.9, 0.95))),
            (Muon(), lambda ps: torch.optim.Muon(ps, lr=0.001)),
        ):
            with self.subTest(rule=rule):
                params = dict(w=torch.randn(8, 4), v=torch.randn(4, 8))
                state = rule.initial(params)
                ref = {k: p.clone() for k, p in params.items()}
                opt = reference(ref.values())
                for _ in range(3):
                    grads = {k: torch.randn_like(p) for k, p in params.items()}
                    for k, p in ref.items():
                        p.grad = grads[k]
                    opt.step()
                    params, state = rule(params, grads, state)
                    torch.testing.assert_close(params, ref, atol=2e-6, rtol=1e-5)

    def test_tensor_cut(self):
        def program(x, w, gain):
            hidden = x @ w
            z = hidden * gain
            return (z + z) @ w

        inputs = [torch.randn(7, 4), torch.randn(4, 4), torch.randn(4)]
        r = analyze(program, *inputs)
        self.assertEqual(r["summary"]["macs"], 224)
        self.assertEqual(r["summary"]["largest_broadcast"], 7)
        self.assertEqual(r["nodes"][-2]["inputs"], ["mul", "mul"])
        cut = glue(r, r["nodes"][-1]["inputs"][0])
        self.assertEqual(cut, dict(boundary=["gain_1", "mm"], internal=["add", "mul"]))

    def test_reference_dots(self):
        with TemporaryDirectory() as root:
            x = torch.randn(2, 3)
            report = analyze(lambda x: x @ x.T, x, circuits=root)
            s = report["summary"]
            self.assertEqual(s["priced_macs"], 12)
            self.assertGreater(s["dot_gates"], 0)

    def test_survey(self):
        x = torch.ones(2)
        complete = analyze(lambda x: x * x, x, survey=True)
        self.assertGreater(complete["summary"]["surveyed_gates"], 0)
        self.assertEqual(complete["holes"], [])
        partial = analyze(torch.sin, x, survey=True)
        self.assertTrue(partial["holes"] or partial["summary"]["surveyed_gates"] > 0)
        self.assertEqual(len(partial["holes"]), partial["summary"]["holes"])

    def test_mutation(self):
        def f(x):
            y = x.clone()
            z = y.view(-1)
            z.add_(1)
            return y.square()

        report = analyze(f, torch.ones(2, 3))
        self.assertIn("aten.add.Tensor", report["summary"]["operations"])
        self.assertNotIn("aten.add_.Tensor", report["summary"]["operations"])
        with self.assertRaisesRegex(ValueError, "mutation"):
            analyze(lambda x: x.add_(1), torch.ones(1))

    def test_recipes(self):
        for recipe in RECIPES:
            with self.subTest(recipe=recipe):
                model, batch = example(recipe, width=8, depth=6, batch=1, context=4)
                if recipe == "rollout":
                    _, target, noise = batch
                    noise.zero_().scatter_(2, target.unsqueeze(-1), 100.0)
                step, inputs = training_step(model, batch, AdamW())
                report = analyze(step, *inputs)
                json.dumps(report)
                weights = [n for n in report["nodes"] if n.get("requires_grad")]
                self.assertEqual(
                    len(weights), sum(p.requires_grad for p in model.parameters())
                )
                for n in weights:
                    self.assertNotEqual(n["id"], report["outputs"][n["input"]])
                if recipe == "scale":
                    gains = {n["id"] for n in weights}
                    repeats = [
                        (k, v)
                        for n in report["nodes"]
                        for k, v in n.get("broadcast", {}).items()
                        if k in gains
                    ]
                    self.assertEqual(len(gains), 12)
                    self.assertEqual(set(repeats), {(k, 4) for k in gains})
                    # A gain also occurs in the backwards pass if an earlier
                    # layer needs the gradient with respect to its activation.
                    self.assertGreater(len(repeats), len(gains))
                self.assertGreater(report["summary"]["macs"], 0)
                self.assertIsNone(report["summary"]["dot_gates"])
                graph = capture(step, *inputs)
                with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                    expected = step(*inputs)
                with torch.no_grad():
                    torch.testing.assert_close(graph(*inputs), expected)
                loss, params, state = expected
                self.assertGreater(loss.item(), 0)
                self.assertTrue(
                    any(
                        not torch.equal(params[k], p)
                        for k, p in model.named_parameters()
                    )
                )
                self.assertEqual(state[0].item(), 1)
