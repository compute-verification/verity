"""Build the experimental Lean modules needed by a calibration in a clean directory."""

import os
import shutil
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path

LEARNING = Path(__file__).resolve().parents[1]
ROOT = LEARNING.parents[1] / "experimental"


@contextmanager
def checked(*modules):
    if not shutil.which("lean"):
        raise SystemExit(
            f"Put {(ROOT / 'lean-toolchain').read_text().strip()} on PATH."
        )

    with tempfile.TemporaryDirectory() as tmp:

        def lean(*args, source=None):
            subprocess.run(
                ["lean", "-j1", "-DwarningAsError=true", "-Dbackward.proofsInPublic=true", *args],
                check=True,
                text=True,
                input=source,
                cwd=ROOT,
                env=dict(os.environ, LEAN_PATH=tmp),
            )

        def build(name):
            path = Path(*name.split("."))
            out = (Path(tmp) / path).with_suffix(".olean")
            if out.exists():
                return
            root = ROOT if path.parts[0] in ("verity", "security") else LEARNING
            src = root / path.with_suffix(".lean")
            # Lean resolves ordinary, public and meta imports alike.
            deps = subprocess.check_output(
                ["lean", "--src-deps", str(src)],
                env=dict(os.environ, LEAN_SRC_PATH=str(ROOT)),
                cwd=ROOT,
                text=True,
            )
            for dep in map(Path, deps.splitlines()):
                if dep.is_relative_to(ROOT):
                    build(".".join(dep.relative_to(ROOT).with_suffix("").parts))
            out.parent.mkdir(exist_ok=True, parents=True)
            lean("-R", str(root), "-o", str(out), str(src))

        for module in modules:
            build(module)
        yield lean
