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
                ["lean", "-j1", "-DwarningAsError=true", *args],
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
            for line in src.read_text().splitlines():
                if line.startswith(("import verity.", "import security.")):
                    build(line.split()[1])
            out.parent.mkdir(exist_ok=True, parents=True)
            lean("-R", str(root), "-o", str(out), str(src))

        for module in modules:
            build(module)
        yield lean
