"""narrow_u.py, run as written: every check passes and every mutation is caught."""
from __future__ import annotations

import pytest
from theory_case import run_theory


@pytest.mark.slow
def test_narrow_u(tmp_path):
    """co32c and Dither-C's cohalf Q Kᵀ with U on ±8, ±16, ±32 (the bench's co32c-uN and co32c-u16-cohalf arms):
    ranges, the served identity, freshness at the zero instance, F₂ cross ranks, the TS model's bit-sliced routes and
    the byte-field table; about 17 s, the cross ranks."""
    assert run_theory(tmp_path, "narrow_u.py", min_checks=34) == 8
