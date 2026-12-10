"""Hopper (sm_90) bindings of the B1 typed serving program, profile `b1-hopper`.

On an H100 the eager batch-invariant profile executes two functions that differ bit-for-bit from the Ampere/Ada
ones `b1.py`'s B1 composites are bound to:

* the batch-invariant Triton GEMM compiles `tl.dot` to `wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16`
  (SASS `HGMMA.64x128x16.F32.BF16`) instead of `mma.sync.m16n8k16`: one accumulator coordinate takes all 16
  products *and* the accumulator in one grouped sum through a 26-bit adder with exponent floor -133 (Ampere: two
  groups of 8, 25 bits, -132).  Pinned by the campaign under `gpu/tc-hopper/` as the registered total function
  `veritor.tensor-core.hopper_bf16_wgmma_k16@1` (`veritor.core.silicon_total.HOPPER_BF16_WGMMA_K16`); the
  primitive here is `HopperBF16WgmmaDot16`;
* attention runs FlashAttention-3 (`flash::FlashAttnFwdSm90`, hdim 128, causal, `--use_fast_math`): kBlockN = 128
  keys per online-softmax block (FA2: 64), the same per-row recurrence otherwise (`hopper/softmax.h` at
  vllm-flash-attn 506341a1: `scores_scale = exp2((m_prev - m_cur) * scale_log2)`, `row_sum = row_sum * scale + p...`
  contracted by nvcc into one FFMA, `p = exp2(s * scale_log2 - m * scale_log2)`, `O = O * scale` then the P·V
  `wgmma` chain), and the epilogue `inv = (sum == 0 || sum != sum) ? 0 : 1 / sum` (FA2: `? 1`) — `Fa3InvSum`.

The program is `b1.py`'s `Serve_v2` under the statics `GEMM_HOPPER` and `ATTENTION_FA3` (`SERVE_HOPPER`): the k16 step, kBlockN
and the epilogue's inverse are its only differences from the Ampere eager program.
"""

from __future__ import annotations

from verity.circuits.defs import primitive
from verity.circuits.ops.prims import HopperBF16WgmmaDot16
from verity.circuits.silicon.total import HOPPER_BF16_WGMMA_K16, tc_dot_total
from verity_vllm.definitions.registry import b1
from verity_vllm.definitions.registry import prims as P
from verity_vllm.definitions.registry.prims import F32, f32_is_nan

# ---------------------------------------------------------------------------------------------------------
# primitives
# ---------------------------------------------------------------------------------------------------------


def _hopper_total():
    """The step's definition of record: `verity.circuits.silicon.total` (veritor's `core/silicon_total.py` promoted verbatim, stdlib only,
    Python >= 3.12); the Verity pod runtime is 3.12, so the definition itself evaluates."""
    return HOPPER_BF16_WGMMA_K16, tc_dot_total


# `verity.circuits.silicon.total.HOPPER_BF16_WGMMA_K16` (the measured pipeline): the relation's parameters, stated once in core.
HOPPER_WGMMA_K = HOPPER_BF16_WGMMA_K16.k                       # 16 operand pairs per step (one group: all sixteen products + acc)
HOPPER_WGMMA_WIDTH = HOPPER_BF16_WGMMA_K16.width               # 26-bit adder
HOPPER_WGMMA_ZERO_EXPONENT = HOPPER_BF16_WGMMA_K16.zero_exponent  # exponent floor -133


def hopper_wgmma_dot16_total(acc_bits: int, a, b) -> int:
    """`D = acc + sum_{k<16} a[k]*b[k]` on EVERY encoding as `verity.circuits.silicon.total.tc_dot_total(HOPPER_BF16_WGMMA_K16, ...)`
    defines it (one group of sixteen products + the accumulator, 26-bit adder, floor -133, the NaN / infinity / sticky-overflow /
    +0 / subnormal rules of the total step) on the Hopper pipeline.  tests/program/test_derived_rows.py holds the registered primitive
    to it word for word."""
    return tc_dot_total(HOPPER_BF16_WGMMA_K16, acc_bits, a, b)


@primitive("Fa3InvSum", 1, [("sum", F32)], F32, conformance="exact-model-tested", tables=(("rcp", "library"),))
def Fa3InvSum(s: int) -> int:
    """FA3 `Softmax::finalize` (hopper/softmax.h): `inv_sum = (sum == 0.f || sum != sum) ? 0.f : 1.f / sum` under
    `--use_fast_math` (`1.f / sum` -> `rcp.approx.ftz.f32`, MUFU.RCP), then `scores_scale = inv_sum * 1.f`.  Tested on
    the reachable domain (sum > 0) through every exact FA3 attention leaf of the H100 correspondence; the degenerate
    branch (sum == 0 or NaN -> 0; FA2 gives 1) is read from the source and unreachable on finite operands."""
    if (s & 0x7FFFFFFF) == 0 or f32_is_nan(s):
        return 0
    return P.MufuRcpFtz.evaluate(s)


KBLOCK_N_FA3 = 128  # tile_size_fwd_sm90(hdim 128, causal) -> kBlockN = 128 for both kBlockM = 128 and the one-warpgroup 64

# FA3's per-iteration Check_inf chain (`Attention_v4`, `TargetProfile.fa3_construction`) registers with the Hopper bindings, so every process
# that decodes a Hopper Program can decode one built under that construction
from verity_vllm.definitions.registry import fa3_check_inf  # noqa: E402, F401
# FA2's (`Attention_v5`, the Hopper k16 step's FA2 on cc 12.0) likewise
from verity_vllm.definitions.registry import fa2_check_inf  # noqa: E402, F401
# and FA2's softcapped chain under it (`AttentionSoftcap_v2`)
from verity_vllm.definitions.registry import fa2_softcap  # noqa: E402, F401

# --- the Hopper eager profile as a binding record of b1's factored `Serve_v2` -----------
GEMM_HOPPER: dict = {"DOT": HopperBF16WgmmaDot16}
ATTENTION_FA3: dict = {"BN": KBLOCK_N_FA3, "DOT": HopperBF16WgmmaDot16, "INV": Fa3InvSum}


def SERVE_HOPPER(C: dict, LP: int, STEPS: int):
    """The Hopper eager program: `Serve_v2` under `GEMM_HOPPER` / `ATTENTION_FA3` / `b1.norm_bundle(C)` — the norm record
    is b1's (the H100 runs the same Triton and CUDA RMSNorm kernels)."""
    return b1.serve_v2(C, LP, STEPS, gemm=GEMM_HOPPER, attention=ATTENTION_FA3)
