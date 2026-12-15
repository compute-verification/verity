"""nosum.py, run as written: every non-issue unit is enumerated and classified, the exactness/freshness physics holds,
and the machine model's floors price every side route >= 16 MACs/word; every mutation is caught."""
from __future__ import annotations

from theory_case import run_theory


def test_nosum(tmp_path):
    """The NOSUM classification and its checkable physics (texture convex hull, ROP saturation, reducer sum, mover copy,
    the uniform-datapath exception) plus the floors cross-check: only running it checks the claims."""
    assert run_theory(tmp_path, "nosum.py", min_checks=19) >= 3
