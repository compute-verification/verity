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
from learning.measure import probe  # noqa: E402


def invoke(*args):
    return subprocess.run(
        [sys.executable, str(HERE / "run.py"), *args], text=True, capture_output=True
    )


class Learning(unittest.TestCase):
    def test_named_attacks(self):
        listing = invoke("--list")
        self.assertEqual(listing.returncode, 0, listing.stderr)
        self.assertIn("breadth", listing.stdout)
        self.assertEqual(invoke().stdout, listing.stdout)
        missing = invoke("unknown", "--dry-run")
        self.assertNotEqual(missing.returncode, 0)
        self.assertIn("--list", missing.stderr)
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "output"
            named = invoke("breadth", "--dry-run", "--output", dest)
            custom = invoke(HERE / "breadth.toml", "--dry-run", "--output", dest)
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
            result = invoke(HERE / "attack.toml", "--output", root, "--expand")
            self.assertEqual(result.returncode, 0, result.stderr)
            with (root / "dataset.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 8)
            self.assertNotEqual(
                invoke(HERE / "attack.toml", "--output", root).returncode, 0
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
            spec = Path(tmp) / "selection.toml"
            spec.write_text(
                (HERE / "attack.toml").read_text() + '\nmeasures = ["phi3"]\n'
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
