"""scalar_route.py, run as written: the class-P escape shapes are enumerated and each is excluded below 2.03 issue slots
without tables (joint packing overflows past 2 rows, hashing is not the committed word, count-coefficient and bit-sliced are
measured above 2.03), and every mutation is caught."""
from __future__ import annotations

from theory_case import run_theory


def test_scalar_route(tmp_path):
    """The escape-shape search and its checkable arithmetic (concrete 2-row vs 3-row SWAR overflow, hash != committed word,
    the no-table floor cross-check): only running it checks the claims, and the mutations confirm a cheaper packing or a
    single-input word would be caught."""
    assert run_theory(tmp_path, "scalar_route.py", min_checks=16) >= 3
