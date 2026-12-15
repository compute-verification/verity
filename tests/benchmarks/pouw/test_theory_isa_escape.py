"""isa_escape.py, run as written: every committed-word candidate the red team names (warp/L2/TMA reductions, atomics, the
low-precision, 1-bit and FP64 MMA forms, the dot-product instructions, DPX, SIMD/SAD, texture, copies, packing tricks, the wide
multiply, the uniform datapath beside async tensor) is enumerated and closed, with the bit-exact decomposition and
exactness facts verified and the floors cross-checked; every mutation is caught."""
from __future__ import annotations

from theory_case import run_theory


def test_isa_escape(tmp_path):
    """The ISA-escape reconciliation and its checkable arithmetic (reducers have no multiply, a cross-lane reduce as a
    fold costs 32 lane-instructions/word > duo's 3, SAD != dot product, the 64-plane b1 and 4-nibble s4 int8
    reconstructions, f16/bf16/f64 exactness vs E4M3/E3M2/E2M3/E2M1, every tensor form's int8 TOPS <= IMMA's, the
    floors): only running it checks the claims."""
    assert run_theory(tmp_path, "isa_escape.py", min_checks=50) >= 4
