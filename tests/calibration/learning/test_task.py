"""Exercise the same CLI a new checkout uses, without any Python dependencies."""

import json
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[3] / "calibration/learning/run.py"


def run(*args, check=True):
    return subprocess.run(
        [sys.executable, "-B", "-S", str(SCRIPT), "task", *args],
        check=check,
        text=True,
        capture_output=True,
    )


class Task(unittest.TestCase):
    @unittest.skipUnless(
        shutil.which("lean"), "put Lean 4.34.0 on PATH for task calibration"
    )
    def test_minima(self):
        result = run("--t", "512", "216", "0")
        rows = [json.loads(row) for row in result.stdout.splitlines()]
        self.assertEqual(len(rows), 18)
        exact = {
            "choice": {26: None, 28: None, 29: 13},
            "whole": dict.fromkeys((26, 28, 29), 10),
        }
        for row in rows:
            self.assertEqual(row["max_input"], 21)
            self.assertEqual(row["draws"], 512)
            ideal = exact[row["program"]][row["c"]]
            self.assertEqual(row["ic"], {0: 0, 216: 10, 512: ideal}[row["t"]])

    @unittest.skipUnless(shutil.which("lean"), "put Lean 4.34.0 on PATH")
    def test_three_ports(self):
        for k_loc, c_tot, minimum in [(4, 30, 12), (3, 30, None), (4, 29, None)]:
            result = run(
                "--program",
                "triple",
                "--c-loc",
                "9",
                "10",
                "--k-tot",
                "12",
                "--k-loc",
                str(k_loc),
                "--c-tot",
                str(c_tot),
            )
            low, high = map(json.loads, result.stdout.splitlines())
            self.assertIsNone(low["ic"])
            self.assertEqual(high["ic"], minimum)
            self.assertEqual((high["k_loc"], high["c_tot"]), (k_loc, c_tot))

    def test_rejects_invalid_experiments(self):
        for args in [
            ("--c", "-1"),
            ("--t", "513"),
            ("--max-input", "-2"),
            ("--k-loc", "-1"),
            ("--c-tot", "-1"),
            ("--program", "new"),
        ]:
            with self.subTest(args=args):
                self.assertEqual(run(*args, check=False).returncode, 2)
