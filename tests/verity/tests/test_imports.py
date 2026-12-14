"""Importing the wire, which holds the record entry, or the hardware description reads no sheet; the release order's formats load the
standard library alone."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

CARD_FILES = Path(__file__).resolve().parents[3] / "calibration/hardware/cards"
NODE_FILES = Path(__file__).resolve().parents[3] / "calibration/hardware/nodes"
RELEASE = Path(__file__).resolve().parents[3] / "verity/release.py"

READS = """
import os, sys
seen = []
sys.addaudithook(lambda event, args: seen.append(args[0]) if event in ("open", "os.scandir", "os.listdir") else None)
import verity.channel, verity.hardware.device
sheets = set(sys.argv[1:])
read = sorted({os.fspath(p) for p in seen if isinstance(p, (str, os.PathLike))
               and (os.fspath(p) in sheets or os.path.dirname(os.fspath(p)) in sheets)})
sys.exit("\\n".join(read) or None)
"""
"""What a fresh interpreter runs: the two imported under an audit hook, then each card or node file, or directory of
them, that the imports opened or listed, printed as the exit's message."""


def test_the_record_and_the_site_read_no_sheet_on_import() -> None:
    """In an interpreter of its own, since this process's other tests read the sheets: importing the two opens no card
    file or node file and lists neither directory, so the hardware description's readers of them run only when called."""
    done = subprocess.run([sys.executable, "-c", READS, str(CARD_FILES), str(NODE_FILES)], capture_output=True, text=True)
    assert done.returncode == 0 and not done.stderr, (
        "importing verity.channel and verity.hardware.device read these sheets (or failed): read a card or a node file only "
        f"where a reader is called, never at import\n{done.stderr}")


def test_the_release_formats_load_the_standard_library_alone() -> None:
    """Both a verifier and a prover load the release order's formats (`verity.release`), so they name no module
    outside the standard library, at load or inside a function."""
    tree = ast.parse(RELEASE.read_text())
    named = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    named |= {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module and not n.level}
    assert not any(isinstance(n, ast.ImportFrom) and n.level for n in ast.walk(tree)), "a relative import"
    assert {m.split(".")[0] for m in named} - {"__future__"} <= set(sys.stdlib_module_names), sorted(named)
