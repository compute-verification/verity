import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from learning import build, corpus
from learning.conjectures.coverage import ADVICE, witness
from learning.experiments.curves import records
from learning.matrices import macs, products
from learning.population import priced
from learning.programs.transformer import Decoder
from learning.programs.updates import PROGRAMS, adapt, run_program
from learning.witnesses import blocks
from learning.witnesses.projections import (
    check,
    coverage,
    encode,
    locate,
    schedule,
    sources,
)
from torch.utils._python_dispatch import TorchDispatchMode


class Reads(TorchDispatchMode):
    """Observe the right hand side of each actual forward mm before any update."""

    def __init__(self):
        super().__init__()
        self.trace = []
        self.active = False

    def start(self, model, inputs):
        self.active = True
        self.trace.append([])

    def stop(self, *args):
        self.active = False

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if self.active and func == torch.ops.aten.mm.default:
            self.trace[-1].append(args[1].T.clone())
        return func(*args, **(kwargs or {}))


class Programs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_literal_decoder_on_real_reads(self):
        torch.manual_seed(412)
        start = Decoder(8, 6, 4)
        batches = [torch.randint(256, (2, 5)) for _ in range(3)]
        for arm in PROGRAMS:
            with self.subTest(arm=arm):
                model = adapt(start, arm)
                plan = schedule(arm, 3, 8, 6)
                names = [name for name, *_ in sources(model)]
                initial = {
                    name: start.get_submodule(name.removesuffix(".base"))
                    .weight.detach()
                    .bfloat16()
                    for name, m in plan["matrices"].items()
                    if not m["extra"]
                }
                reads = Reads()
                hooks = [
                    model.register_forward_pre_hook(reads.start),
                    model.register_forward_hook(reads.stop),
                ]

                def score(m):
                    return m(batches[0]).item()

                with (
                    reads,
                    torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False),
                ):
                    result = run_program(
                        model, arm, batches, 0.003, 3, [3], lambda m: m
                    )
                for h in hooks:
                    h.remove()
                self.assertEqual(len(result), 1)
                torch.testing.assert_close(
                    score(model), score(result[0]), rtol=1e-5, atol=1e-5
                )
                self.assertEqual(len(reads.trace), 3)
                trace = [dict(zip(names, row, strict=True)) for row in reads.trace[:3]]
                self.assertTrue(
                    all(w.dtype == torch.bfloat16 for r in trace for w in r.values())
                )
                for budget in (0, 2051, 2**24):
                    payload = encode(plan, budget, trace)
                    check(plan, budget, initial, trace, payload)
                    self.assertLessEqual(payload.numel() * 16, budget)
                self.assertEqual(coverage(plan, 2**24)[1], 0)
                if payload.numel():
                    payload.view(torch.int16)[0] ^= 1
                    with self.assertRaises(ValueError):
                        check(plan, budget, initial, trace, payload)

    def test_scale_fold(self):
        start = Decoder(8, 6, 4)
        x = torch.randint(256, (2, 5))
        for arm in ("scale", "scale-norm", "scale-norm-last", "scale-norm-4bit"):
            model = adapt(start, arm)
            torch.testing.assert_close(model(x), start(x))
            trained = run_program(model, arm, [x, x], 0.01, 2, [2], lambda m: m)[0]
            self.assertEqual(trained.state_dict().keys(), start.state_dict().keys())
            torch.testing.assert_close(model(x), trained(x))
            self.assertFalse(
                torch.equal(start.blocks[-1].out.weight, trained.blocks[-1].out.weight)
            )
            self.assertEqual(witness(arm, 28, 0)["uncovered_macs"], 0)

    def test_forward_state(self):
        from learning.witnesses import state

        arm = "scale-norm-4bit"
        with torch.device("meta"):
            model = adapt(Decoder(256, 6, 256), arm)
            self.assertEqual(
                4 * sum(m.offset.numel() for m in state.vectors(model)), 57344
            )
        start = Decoder(16, 6, 8)
        model = adapt(start, arm)
        with torch.no_grad():
            for layer in state.vectors(model):
                layer.offset.uniform_(-0.2, 0.2)
        payload = state.encode(model)
        replay = state.restore(adapt(start, arm), payload)
        self.assertTrue(torch.equal(payload, state.encode(replay)))
        rows = torch.randint(256, (3, 9))

        def trace(net):
            values = []

            def record(layer, args, out):
                values.append((args[0].detach().clone(), out.detach().clone()))

            handles = [
                m.register_forward_hook(record)
                for m in net.modules()
                if isinstance(m, torch.nn.Linear)
            ]
            values.append(net(rows).detach())
            for handle in handles:
                handle.remove()
            return values

        torch.testing.assert_close(trace(model), trace(replay), rtol=0, atol=0)
        with self.assertRaises(ValueError):
            state.restore(replay, payload[1:])
        with self.assertRaises(ValueError):
            state.encode(adapt(start, "scale-norm"))

    def test_versions(self):
        first, last = [witness("spread-dense-" + s, 17) for s in ("first", "last")]
        self.assertEqual(first["macs"], last["macs"])
        self.assertGreater(first["uncovered_macs"], last["uncovered_macs"])
        for arm in ("norm", "accumulate", "shift"):
            self.assertEqual(witness(arm, 12, 0)["uncovered_macs"], 0)
        plan = schedule("fixed-6x4", 4)
        name = "blocks.0.qkv.a"
        self.assertEqual(
            locate(plan, 2**30, name, 0, 0, 0), locate(plan, 2**30, name, 3, 0, 0)
        )
        self.assertEqual(locate(plan, 0, name, 3, 0, 0), ("uncovered", None))

    def test_dense_once(self):
        row = dict(
            phase="search",
            device="rocm",
            experiment="continuation",
            seed=3,
            width=256,
            depth=6,
            batch=64,
            context=256,
            steps=[2048],
            arm="local-dense-last",
            lr=0.003,
            checkpoints=[17],
            loss=[1.5],
        )
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for item in records(root, row):
                corpus.append(root, item)
            [(item, cost)] = list(priced(root, lambda shape: macs({shape: 1})))
            self.assertEqual(
                cost, 2048 * macs(products("full")[0]) + witness(row["arm"], 17)["macs"]
            )

    def test_reference_input(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            row = build.prepare(root, "local-dense-last", 3, 0.003, ADVICE)
            row = json.loads(json.dumps(row))
            self.assertEqual([p["batches"] for p in row["phases"]], [2, 1])
            ref = build.inspect(root, row, "blocks.5.qkv.base", 2, 1, 0, 7)
            self.assertEqual(ref["source"], ("initial", 7))
            self.assertGreater(row["reference_dot_gates"], row["macs"])

            def price(key, depth):
                return blocks.chain(corpus.read_bytes(root, "circuits", key), depth)

            result = blocks.analyze(root, row, 536_700_000_000_000, 65_536, price)
            self.assertLess(result["blocks"], result["all_paid_blocks"])
            self.assertEqual(
                result["initial_macs"], 3 * witness("full", 1)["projection_macs"]
            )
            self.assertEqual(
                sum(p["copies"] * p["blocks"] for p in result["profiles"]),
                result["blocks"],
            )
            with self.assertRaises(ValueError):
                price(ref["circuit"], 255)
