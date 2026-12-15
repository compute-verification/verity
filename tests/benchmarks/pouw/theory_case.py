"""Run one PoUW theory script and check its exact-kit verdict."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

from exact_kit.checks import SCHEMA


def run_theory(tmp_path: Path, name: str, *, min_checks: int) -> int:
    """Return the number of mutations caught after verifying every check and mutation."""
    script = Path(__file__).resolve().parents[3] / "calibration" / "pouw" / "theory" / name
    digest = hashlib.sha256(script.read_bytes()).hexdigest()
    verdict = tmp_path / "verdict.json"
    proc = subprocess.run([sys.executable, "-B", str(script), "--mutations", "--verdict", str(verdict)],
                          capture_output=True, text=True, cwd=tmp_path)
    assert proc.returncode == 0, proc.stdout[-4000:] + proc.stderr[-4000:]
    doc = json.loads(verdict.read_text(encoding="utf-8"))
    assert doc["schema"] == SCHEMA and doc["ok"] and doc["mutations_run"]
    assert doc["script"] == {"name": name, "sha256": digest}
    counts = doc["counts"]
    assert counts["checks"] == counts["checks_ok"] == len(doc["checks"]) >= min_checks
    assert counts["mutations"] == counts["mutations_caught"] == len(doc["mutations"])
    assert all(check["ok"] for check in doc["checks"])
    assert all(m["caught"] for m in doc["mutations"])
    return counts["mutations_caught"]
