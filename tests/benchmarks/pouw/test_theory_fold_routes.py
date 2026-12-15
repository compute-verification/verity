"""fold_routes.py, run as written: every check passes and every mutation is caught."""
from __future__ import annotations

from theory_case import run_theory


def test_fold_routes(tmp_path):
    """The battery: the brief's fold routes on sm_120 (fx1), the H200 (li) and the B200 (li heavy), each bit-exact
    against `segment`'s reference fold or refuted, priced at its device's certificate, with the superoptimizer's
    single- and two-instruction searches. The claims are computed, so only running the script checks them; about 1 s."""
    assert run_theory(tmp_path, "fold_routes.py", min_checks=27) >= 3
