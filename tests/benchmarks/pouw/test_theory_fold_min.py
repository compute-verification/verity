"""fold_min.py, run as written: every check passes and every mutation is caught."""
from __future__ import annotations

from theory_case import run_theory


def test_fold_min(tmp_path):
    """The battery: the IMAD-pipe program for a keyed round's constant XOR, bit-exact against the reference
    keyed round at random and at li's keys, priced at every headline certificate, and the B200 sheet's cheater LP
    re-solved with it open. The claims are computed, so only running the script checks them; about 2 s."""
    assert run_theory(tmp_path, "fold_min.py", min_checks=14) >= 3
