"""attn_noise.py, run as written: every check passes and every mutation is caught."""
from __future__ import annotations

import pytest
from theory_case import run_theory


@pytest.mark.slow
def test_attn_noise(tmp_path):
    """Adopted P·V's and cohalf QKᵀ's F₂ cross ranks at B3's instances (zero, P = 0, V = 0, one-hot and
    uniform P, random), B3's two premises collapsing (one-sided noise, row dither), the grind's h, the in-proof noise
    compressions a unit and the grind bound a seed; about 8 s, the cross ranks."""
    assert run_theory(tmp_path, "attn_noise.py", min_checks=9) == 2
