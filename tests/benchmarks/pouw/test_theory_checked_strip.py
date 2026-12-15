"""checked_strip.py, run as written: every check passes and every mutation is caught."""
from __future__ import annotations

import pytest
from theory_case import run_theory


@pytest.mark.slow
def test_checked_strip(tmp_path):
    """The script's exact claims about CO-Dither on the linears and on P·V (cross ranks at every instance, SAT tensor
    ranks, collapses, s32 identities, priced strategies, the TS-model tables): only running it checks them, since each
    is computed (about 80 s, most of it the F₂ cross ranks at 512 coin bits)."""
    assert run_theory(tmp_path, "checked_strip.py", min_checks=40) >= 2
