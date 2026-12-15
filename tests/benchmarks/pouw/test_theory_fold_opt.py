"""fold_opt.py, run as written: the FOLD-OPT lower bound holds and every mutation is caught, and the script's duo step
matches receipts/receipt_folds.py byte for byte."""
from __future__ import annotations

import fold_opt as F
import pytest
from theory_case import run_theory

from verity.protocols.accounting.compute.pouw.verifier.receipts import receipt_folds as R


def test_fold_step_matches_receipts():
    """fold_opt's inlined duo word is the one in receipt_folds.py (the reference of record)."""
    rng = F.lcg(0x1234)
    a = F.pick_key_ok_r9()
    for _ in range(200):
        y, z, d, k = next(rng), next(rng), next(rng), next(rng)
        for r in (5, 11, 17, 29):
            ry, rz = R.duo_word(y, z, d, k, a, r)
            assert F.duo_yp(y, z, d, k, a, r) == ry
            assert F.duo_zp(y, z, d, k, a, r) == rz


@pytest.mark.slow
def test_fold_opt(tmp_path):
    """The superoptimisation search and the structural/algebraic lower bound: neither output of the duo word is a single
    sm_120 integer instruction (XOR-then-multiply does not fuse; the width-4 search is exhaustive over all 256 LUTs), so
    the word needs >= 3 instructions; the chain is serial and admits no SWAR or homomorphism. Only running it checks the
    claims, and the mutations confirm the search catches a cheaper fold."""
    assert run_theory(tmp_path, "fold_opt.py", min_checks=15) >= 3
