"""Small calibration checks, including an independent evaluation of the exported gates."""

import csv
import gzip
import json
import subprocess
import sys
import tempfile
import unittest
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = ROOT / "calibration/learning"
sys.path.insert(0, str(HERE))
from learning.fixtures.measure import probe  # noqa: E402


def invoke(*args):
    return subprocess.run(
        [sys.executable, str(HERE / "run.py"), *args], text=True, capture_output=True
    )


class Learning(unittest.TestCase):
    def test_named_attacks(self):
        listing = invoke("--list")
        self.assertEqual(listing.returncode, 0, listing.stderr)
        for command in (
            "frontier",
            "continuation",
            "regrade",
            "coverage",
            "build",
            "compare-cost",
            "projection-cover",
            "replay-bound",
            "weight-sharing",
        ):
            self.assertIn(command, listing.stdout)
        # Top-level discovery works before tensor libraries are installed.
        help_run = subprocess.run(
            [sys.executable, "-S", str(HERE / "run.py"), "--help"],
            text=True,
            capture_output=True,
        )
        self.assertEqual(help_run.returncode, 0, help_run.stderr)
        self.assertEqual(help_run.stdout, listing.stdout)
        self.assertEqual(invoke().stdout, listing.stdout)
        missing = invoke("unknown", "--dry-run")
        self.assertNotEqual(missing.returncode, 0)
        self.assertIn("invalid choice", missing.stderr)
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "output"
            named = invoke("fixtures", "regression", "--dry-run", "--output", dest)
            custom = invoke(
                HERE / "learning/fixtures/regression.toml",
                "--dry-run",
                "--output",
                dest,
            )
            self.assertEqual(named.returncode, 0, named.stderr)
            self.assertEqual(custom.stdout, named.stdout)
            self.assertIn("192 compatible pairs, 384 rows", named.stdout)
            self.assertFalse(dest.exists())

    def test_one_bit_weight_roles(self):
        # theta, x and a are free. The second MAC uses theta XOR x.
        cases = [
            {"words": [t, x, a, t, t ^ x], "ratio": 0}
            for t, x, a in product(range(2), repeat=3)
        ]
        r = {
            "id": "two-macs",
            "n": 1,
            "d": 1,
            "lr": 1,
            "boolean": 5,
            "ands": 2,
            "free": [0, 1, 2],
            "weights": [0, 3],
            "macs": [[5, 1, 0, 2], [7, 2, 3, 5]],
            "fma_gates": 2,
            "trials": {"bits": cases},
        }
        for c in (0, 1):
            row, _ = probe(r, "bits", c)
            self.assertEqual((row["phi3_half"], row["phi3_all"]), (0, 1 - c))
        with self.assertRaises(ValueError):
            probe(r, "bits", 2)

    def test_run_and_expand(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "result"
            result = invoke(
                HERE / "learning/fixtures/attack.toml", "--output", root, "--expand"
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            with (root / "dataset.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 8)
            self.assertNotEqual(
                invoke(
                    HERE / "learning/fixtures/attack.toml", "--output", root
                ).returncode,
                0,
            )
            with gzip.open(root / "observations.json.gz") as f:
                (record,) = json.load(f)
            with gzip.open(root / (record["id"] + ".bits.json.gz")) as f:
                circuit = json.load(f)
            cases = [e for group in record["trials"].values() for e in group]
            values = [0, (1 << len(cases)) - 1]
            for i, w in enumerate(record["free"]):
                self.assertEqual(
                    circuit["inputs"][str(w)],
                    list(range(len(values), len(values) + 32)),
                )
                values.extend(
                    sum(((e["words"][i] >> b) & 1) << j for j, e in enumerate(cases))
                    for b in range(32)
                )
            first = len(values)
            self.assertEqual(len(circuit["gates"]) - first, int(rows[0]["gates"]))
            for gate in circuit["gates"][first:]:
                a, b = gate["sources"]
                self.assertIn(gate["op"], ("and", "xor"))
                values.append(
                    values[a] & values[b]
                    if gate["op"] == "and"
                    else values[a] ^ values[b]
                )
            for j, e in enumerate(cases):
                for i, want in enumerate(e["output"]):
                    wires = circuit["outputs"][32 * i : 32 * i + 32]
                    self.assertEqual(
                        sum(((values[w] >> j) & 1) << b for b, w in enumerate(wires)),
                        want,
                    )
            for m in circuit["macs"]:
                self.assertEqual(m["weight"], m["right"])
                self.assertEqual(len(m["gates"]), record["fma_gates"])
            self.assertEqual(len(circuit["macs"]), len(record["macs"]))
            from learning.conjectures.weights import measure, upper_bound

            # A complete block reconstructs all weights from free inputs.
            measured = measure(circuit, [range(first, len(values))])
            self.assertEqual(upper_bound(measured, len(values) - first, 1), 0)
            self.assertEqual(upper_bound(measured, len(values) - first - 1, 1), 1)
            spec = Path(tmp) / "selection.toml"
            spec.write_text(
                (HERE / "learning/fixtures/attack.toml").read_text()
                + '\nmeasures = ["phi3"]\n'
            )
            target = Path(tmp) / "rescore"
            res = invoke(spec, "--reuse", root, "--output", target)
            self.assertEqual(res.returncode, 0, res.stderr)
            with (target / "dataset.csv").open() as f:
                row = next(csv.DictReader(f))
            self.assertEqual(invoke("--check", target).returncode, 0)
            with gzip.open(target / "witnesses.json.gz") as f:
                for cert in json.load(f).values():
                    self.assertIn("ninety", cert)
                    self.assertTrue({"beta", "split", "thresholds"}.isdisjoint(cert))
            self.assertNotIn("phi1", row)
            self.assertEqual(row["phi3_all"], rows[0]["phi3_all"])

    def test_two_learners_and_one_witness(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "compare"
            result = invoke("fixtures", "compare", "--output", root)
            self.assertEqual(result.returncode, 0, result.stderr)
            with (root / "dataset.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual({r["learner"] for r in rows}, {"sgd", "explicit"})
            self.assertEqual(len({r["gates"] for r in rows}), 2)
            with gzip.open(root / "observations.json.gz") as f:
                a, b = json.load(f)
            for design in a["trials"]:
                self.assertEqual(
                    [e["output"] for e in a["trials"][design]],
                    [e["output"] for e in b["trials"][design]],
                )
            from learning.fixtures.witness import first_update, reconstruct

            self.assertFalse((root / "reconstructions.json.gz").exists())
            reports = [reconstruct(record, first_update)[0] for record in (a, b)]
            self.assertEqual(len({r["decoder"] for r in reports}), 1)
            for report in reports:
                self.assertEqual(report["advice_bits"], 0)
                self.assertGreater(report["gates"], 1)
                for domain in report["domains"].values():
                    self.assertEqual(domain["phi3_upper_bits"]["100"], 0)

    def test_python_program_with_advice_and_wrong_decoder(self):
        from learning.fixtures import evaluate
        from learning.fixtures.witness import Witness, first_update, reconstruct

        def train(model, batches, lr):
            import torch

            with torch.no_grad():
                for x, y in batches:
                    model[0].weight.add_((y - model(x)).T @ x, alpha=lr)

        def decode(theta, x, y, advice):
            return theta + advice

        result = evaluate(train)
        report, _ = reconstruct(
            result["observations"], Witness(decode, advice=first_update)
        )
        self.assertEqual(report["advice_bits"], 64)
        self.assertEqual(len(result["rows"]), 8)

        def wrong(theta, x, y):
            return (y.T @ x) * 0.125

        with self.assertRaisesRegex(ValueError, "fixed weight wire"):
            reconstruct(result["observations"], wrong)
        with self.assertRaisesRegex(ValueError, "fixed weight wire"):
            reconstruct(
                result["observations"], Witness(first_update, targets=(999, 998))
            )

    def test_weight_cover(self):
        from fractions import Fraction

        from learning.conjectures.weights import measure, upper_bound

        # Three weights all depend on one nonfree input bit. Each pair costs one.
        gates = [dict(op="input", sources=[]), dict(op="xor", sources=[0, 0])]
        gates.extend(dict(op="xor", sources=[1, 0]) for _ in range(3))
        circuit = dict(gates=gates, macs=[dict(weight=[i]) for i in (2, 3, 4)])
        m = measure(circuit, [[2, 3], [3, 4], [2, 4]])
        self.assertEqual(upper_bound(m, 2, 1), Fraction(1, 2))
        self.assertEqual(upper_bound(m, 1, 1), 1)
        circuit["macs"].append(dict(weight=[2]))
        m = measure(circuit, [[1, 2, 2]])
        self.assertEqual(upper_bound(m, 2, 1), Fraction(1, 2))
        with self.assertRaises(ValueError):
            measure(circuit, [[-1]])
