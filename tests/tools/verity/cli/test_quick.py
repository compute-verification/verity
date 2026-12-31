"""Regression tests for the source-only check. No Lean installation required."""
import contextlib
import io
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import verity_cli


class QuickCheck(unittest.TestCase):
    def test_all_checks_run_even_on_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scripts = root / "experimental/constructions"
            scripts.mkdir(parents=True)
            shutil.copy(verity_cli.ROOT / "experimental/check.sh", scripts.parent)
            judge = root / "tools/verity/cli/verity_cli/judge.py"
            judge.parent.mkdir(parents=True)
            judge.write_text("""from pathlib import Path
def main(paths):
    assert paths == ["experimental", "security/Proofs"]
    Path("judge.ran").touch()
    return Path("judge.fail").exists()
""")
            for name in ("duplicates", "names", "vocabulary"):
                (scripts / f"{name}.py").write_text(
                    f'from pathlib import Path\nPath("{name}.ran").touch()\n'
                    f'raise SystemExit(Path("{name}.fail").exists())\n')
            checks = {"judge", "duplicates", "names", "vocabulary"}
            for failure in [None, *sorted(checks)]:
                with self.subTest(failure=failure), patch.object(verity_cli, "ROOT", root):
                    if failure:
                        (root / f"{failure}.fail").touch()
                    self.assertEqual(verity_cli.main(["check", "--quick"]), int(bool(failure)))
                    self.assertEqual({p.stem for p in root.glob("*.ran")}, checks)
                    for p in [*root.glob("*.ran"), *root.glob("*.fail")]:
                        p.unlink()

    def test_core_collisions_require_a_current_reason_for_the_whole_group(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "experimental"
            scripts = root / "constructions"
            scripts.mkdir(parents=True)
            source = verity_cli.ROOT / "experimental/constructions/duplicates.py"
            script = scripts / source.name
            shutil.copy(source, script)
            with patch.object(sys, "path", [str(scripts), *sys.path]), patch.dict(sys.modules):
                import duplicates as checker

            def check(*args):
                with patch.object(sys, "argv", [str(script), *args]), contextlib.redirect_stdout(io.StringIO()):
                    return checker.main()

            for area, name, arg in [("verity", "first", "source"), ("security", "second", "target")]:
                (root / area).mkdir()
                (root / area / "A.lean").write_text(
                    f"def {name} ({arg} : List Nat) : Nat := {arg}.length + {arg}.length + 1 + 2\n")
            checker.TWICE = {}
            self.assertTrue(check())
            self.assertFalse(check("--review"))
            checker.TWICE["first second"] = " "
            self.assertTrue(check())
            checker.TWICE["first second"] = "Independent fixtures"
            self.assertFalse(check())
            third = root / "verity/B.lean"
            third.write_text((root / "verity/A.lean").read_text().replace("first", "third"))
            self.assertTrue(check())
            third.unlink()
            (root / "security/A.lean").unlink()
            self.assertTrue(check())
