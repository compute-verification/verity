# Library assembly report (ideal/lib-assembly)

Status: done (steps 1-6). Final tests below.

## Merged heads (all at the heads named in the assignment; none had moved)
pilot-gated 12a34e55, math 32cd5280, pointwise 74465c70, norm-rmsnorm 069ec813, quant-quantize 8beeeb84,
linear-gemm 00f99e09, linear-scaled-gemm 03ba68d5, moe-experts ec47c7c6, moe-router 3c2f798e, select-topk 5849959c,
position-rope c6b7b29b, sample-argmax 30600ec7, collective-all-reduce cf88502d, mha-prefill-embedding af713dd7,
reference e775e315.

## Step 1: merge (done, commit 742516259b8)
Merged in order math, pilot-gated, pointwise, norm-rmsnorm, quant-quantize, linear-gemm, linear-scaled-gemm,
moe-experts, moe-router, select-topk, position-rope, sample-argmax, collective-all-reduce, mha-prefill-embedding,
reference (reference carries the pilot rename too). `operations/__init__.py`, `catalog.py` and `attention/__init__.py`
needed nothing: no family edited them (the catalog walks the package). Area `__init__.py` files were added empty by
several branches, no conflict.
Only conflict: `tests/library/circuits/lowering_compare.py`, three σ extensions (quant: `sigma:` = flat sigma_lift
of an unbound Definition; experts: `sigma:` = recursive sigma_lift registered at version+100, clearing the version
table; mha: `sigma(...)` = `deep_sigma` over `versions.lift` with a per-callee override, nothing registered). Kept ONE:
mha's `lift`-based recursive form, named `sigma`, reachable as both `sigma:X` and `sigma(X)`. All family tests that
use σ pass with it. `briefs/` removed in the last merge commit (copy: libdesign/briefs-copy/).
Family tests on the merged tree: 428 passed (19 files, 172 s).

## Step 2: shared fixes (done)
- `tests/tools/verity/circuit_check/pyproject.toml`: `library/circuits/operations` added to the suite's inputs
  (test_circuit_check_inputs passes).
- `lowering_compare.py`: no clock (the `seconds` field and its print are gone); its offenders are gone from
  test_no_wall_clock. That test still fails on two things the base shares (stale ALLOWED entries under
  tests/adapters/vllm, KeyError 'benchmarks/inference_only'): not from this directory.
- tests/test_tree.py, tests/test_boundaries.py, tests/lint: pass (lint's bookkeeping warnings name nothing under
  operations/ or the new tests).
- Environment note: the assignment's PYTHONPATH picks circuit_check from wt/rest's venv; use
  `tools/verity/circuit_check/src` and `verity/protocols/proof/flock/prover/python` of this worktree (libdesign/env.sh).

## Step 3: one vocabulary (done; vocabulary in libdesign/vocabulary.md)
Renames (every renamed sidecar re-pinned with `circuit-check --update-pins`, then each old pin checked under its renamed
key: same `and` and `type` for all; stale keys update-pins leaves behind removed):
- files: linear/gemm.py -> linear/matmul.py, linear/scaled_gemm.py -> linear/scaled_matmul.py (+ references, sidecars,
  pins; test_scaled_gemm.py -> test_scaled_matmul.py). 24 + 13 pins.
- Matmul_v1, MatmulRow_v1: k -> depth, n -> width, biased -> bias (launch_statics too; the numpy reference's bias port
  argument is now bias_words). 24/24 pins same.
- ExpertMatmul_v1 and its inner Calls: k -> depth, n -> width, dot -> step, k_tile -> depth_tile, swap_operands (bool) ->
  scale_order ("activation_first"/"weight_first", ScaledMatmul's word); launch(depth=, width=, step=). 22/22 pins same.
  One pin (ExpertMatmulTile{group_size=32,...,last=False}) is not re-written by circuit-check (its sidecar binds it but
  the run checks 22 targets without it); kept by hand after lowering_compare gave the same and=51626/type.
- MultiHeadAttentionPrefill_v1/Head: dot -> step. 2/2 pins same.
- AllReduce_v1/AllReduceElement_v1: flush_subnormals -> flush_to_zero. 33/33 same.
- TanhBfloat16_v1 -> TanhBf16_v3 (TanhBf16_v1/_v2 are registered by op_circuits; renumber to v1 when it goes;
  `routines()` gained a `version` keyword). 25/25 libdevice pins same.
- ReferenceDot: width -> depth; ReferenceLinear: width -> depth, outputs -> width; ReferenceEmbedding: vocabulary -> rows;
  ReferenceArgmax: vocabulary -> width (reference has no pins file; its 26 tests pass, 31 lowerings same).
- Kept: ArgmaxIndex_v1; `k` only as a top-k count; tuple statics (Matmul routine, AllReduce order/fusion, rope norm)
  listed as a circuit-language limit.

## Step 4: cross-family imports (done)
Pointed at the new form (callers' pins re-checked by circuit-check, 0 failures, and their tests pass):
- activation/gated.py, moe/router.py: old `NvExpf_v2` -> `ExpF32_v1{routine="cuda_expf"}`.
- attention/mha_prefill.py: `F32Sub_v3` -> `SubtractF32_v1{nan="gpu"}`, `F32FmaRm_v4` -> `FmaF32_v1{routine="round_down",
  nan="gpu"}`, `MufuLg2Ftz_v2` -> `SpecialFunctionLog2F32_v1`.
- linear/scaled_matmul.py: the five row quantisers (Fp8ActQuant_v2, Fp8GroupQuantUe8m0_v2, FlashInferFp8Quant1x128_v2,
  Fp8GroupQuantUe8m0Byte_v2, Int8RowQuant_v2) -> `Quantize_v1` at the matching statics; the scale port is reshaped
  (no gates) to the GEMM's x_scale type (Quantize gives Array<1,f32> for one group). ScaledLinear has no pins, so each of the
  five quantisations was lowered whole before and after: all five SAME (and/type: int8 124,261; e4m3 absmax depth 256
  926,845; ue8m0 260,829; mxf8 281,057; flashinfer 306,640; peak 4.7 GB).
Tried and reverted: quant/quantize.py's eight leaves (F32Rint, F32ToS8Rzi, U32And, I32Sub, I32ToF32, F32CeilFtz,
F32LtFtz, Ue8m0CeilByte) -> math's RintF32, ConvertF32ToS8, BitwiseAnd, IntegerSubtract, SignedToF32, CeilF32,
LessThanF32, PowerOfTwoCeilExponentF32: the pins match one for one, but QuantizeGroup's traced (replayed) bodies need each
leaf's word Definition (`trace.word_of`), and none of operations.math's Definitions has one. BLOCKER for deleting
op_circuits: operations.math needs word views (or the quantiser's trace must stop reading words).

### What operations/ still imports from op_circuits (56 import lines in 20 files; 42 outside the numpy references and sidecars)
| importer | imported (op_circuits.registry unless said) | why kept |
|---|---|---|
| activation/gated.py | boolean_fp8.Fp8RowScaleV2 | the FP8 absmax->scale step alone; Quantize has no Definition for the scale alone |
| attention/mha_prefill.py | sparse_mla_trtllm.SparseMlaDots/Values/EndTrtllm, merge_attn_states.MergeAttnStates | their families (sparse MLA, attention-flash) are not merged yet |
| attention/mha_prefill.py | masked_mha_fa4.Ex2Poly3 | a word Definition lifted on bits; math's Exp2F32{polynomial} matches no old pin, so the lift's shape is not shown equal |
| collective/all_reduce.py, position/rope.py | prims (word primitives), b1.f32c, inductor.norm_layout | word bodies lifted to bits through boolean_version; math has no word views |
| embedding.py, moe/experts.py | boolean_gather.gather_bf16/gather_f32, boolean_fp8_moe.gather_e4m3 | the id-multiplexer gather; no operations Definition (select/gather is the sorting-network gather) |
| math/float.py, math/libdevice.py | ~20 builder functions (exp_rn, log_rn, tanh_f32, nv_logf, mufu_lg2, _exp2, ...) and replay/replayed | the routines' gate bodies; must move into operations/math before op_circuits goes (logged by the math session) |
| norm/rmsnorm.py, quant/quantize.py, math/* | boolean_dsa.replayed/replay/bit_ops/own_gates, traced_parts.split/replay | trace-and-replay tooling, not Definitions; belongs in verity/circuits or operations/ tooling |
| quant/quantize.py | boolean_deepgemm.F32LtFtzV2, boolean_dsa.F32CeilFtzV2/I32SubV2/I32ToF32V2/U32AndV2, boolean_gate_ops.Ue8m0CeilByteV2, boolean_int8.F32Rint/F32ToS8Rzi | new forms exist in math but have no word views (above) |
| reference.py, reference_numpy.py | b1, prims, ref_prims | the reference family is word-level by design (the tracer's); needs word primitives |
| sample/speculative.py | rejection_sampler.F32AtIndex | sample-stochastic family not merged |
| *_reference.py, reference_numpy.py (7 files, 13 lines) | op_circuits.numerics twins, ref_prims | numpy references; only tests read them |
| linear/matmul.circuit-check.py | boolean_tf32_wgmma.HopperTf32WgmmaDot8V2 | bindings at an old k-step Definition, the step is a static value |

## Step 6: the old-to-new table (libdesign/switch-map.json; generator libdesign/switchmap.py)
Every one of map.json's 1,433 old ids has an entry: `status` replaced / kept in op_circuits / not ported, `new` (a dict
old pinned binding -> new pinned binding where the pins are equal, else the family's Definition), `evidence` or `reason`,
`reached`, and `blocks_switch` on reached ids without a replacement.
Counts (status, reached): replaced 877 (253 reached), kept in op_circuits 167 (41 reached: 37 Core literals Const*, the
served all-reduce pair, ArgmaxStepF32 v1/v2), not ported 389 (24 reached: indexer, sparse MLA, MergeAttnStates (flash),
MoeFfnTrtllm, MtpEhZero). Of the 253 reached replaced: 128 by an equal pin (directly or through their Boolean version),
125 by family only (their binding has no old pin; the statics come from the family's launch rule).
Reached ids that block the switch (36): AllReduce2_v1, AllReduce_v2 (served NaN form not reproduced); ArgmaxStepF32_v1/_v2
(step shape not reproduced); DsaButterflySet, DsaMaskCount, DsaMaskTag, DsaTopKAtLeast v1/v2 (TopK's old cut pieces: the
adapter must cut at TopK_v1's Calls); DsaIndexer* (4), DsaMqa* (4), DsaLatentRowFp8_v1 (indexer: no session);
SparseMla*Trtllm (10: no session); MergeAttnStates(_Head)_v1 (attention-flash, not merged); MoeFfnTrtllm_v1 (moe-experts:
the whole FFN composition, not kept; the adapter's moe.py names it); MtpEhZero_v1/_v2 (misfiled under argmax, left).

## Step 5: verification (run here, one process at a time, ulimit -v 6.5 GB)
circuit-check on every sidecar (22, -j 1, no --update-pins; a pin that differs is refused by name): 0 failures in all.
- __init__: 0 targets, 0 failures, peak 0.49 GiB
- math/float: 34 targets, 0 failures, peak 0.49 GiB
- math/int: 28 targets, 0 failures, peak 0.49 GiB
- math/libdevice: 26 targets, 0 failures, peak 4.46 GiB
- moe/combine: 5 targets, 0 failures, peak 0.49 GiB
- moe/router: 15 targets, 0 failures, peak 1.06 GiB
- moe/experts: 23 targets, 0 failures, peak 0.95 GiB
- norm/rmsnorm: 42 targets, 0 failures, peak 1.71 GiB
- pointwise: 39 targets, 0 failures, peak 0.49 GiB
- position/rope: 8 targets, 0 failures, peak 1.60 GiB
- quant/quantize: 13 targets, 0 failures, peak 2.57 GiB
- reference: 31 targets, 0 failures, peak 1.31 GiB
- sample/argmax: 38 targets, 0 failures, peak 0.49 GiB
- sample/speculative: 9 targets, 0 failures, peak 1.43 GiB
- select/gather: 45 targets, 0 failures, peak 0.49 GiB
- select/topk: 13 targets, 0 failures, peak 0.49 GiB
- embedding: 3 targets, 0 failures, peak 0.49 GiB
- activation/gated: 12 targets, 0 failures, peak 0.86 GiB
- attention/mha_prefill: 5 targets, 0 failures, peak 0.99 GiB
- collective/all_reduce: 33 targets, 0 failures, peak 0.49 GiB
- linear/matmul: 24 targets, 0 failures, peak 0.49 GiB
- linear/scaled_matmul: 15 targets, 0 failures, peak 2.19 GiB
(reference.circuit-check.py pins nothing: `--update-pins` writes no pin for it and reports no unpinned lowering.)

lowering_compare, every pinned binding of every reached old Definition that has an equal new pin (reached ids, directly or
through their Boolean version: 119 bindings of 91 ids; list in libdesign/reached-pairs.json, results in
libdesign/lc-results.txt): 119/119 SAME, peak 0.85 GiB, none skipped. Two needed the tool's input fixed: circuit-check's pin
key writes a one-element tuple without its comma (`order=((8,(...)))`), which `ast.literal_eval` reads as a pair, so the
two AllReduceMnnvl_v2{SHOT=1,2} -> AllReduce_v1 pairs were rerun with `((8,(...)),)`: same. AllGather_v2 -> the new
AllGather (registered=False, its id collides with the old AllGather_v1) compared by binding the module's object: same.
Reached old pinned bindings with no equal new pin, compared by hand: CublasSplitKGemm_v2 and CublasSplitKGemmF32Out_v2
{K=64,N=3,SPLIT_K=4,DOT=HopperBF16WgmmaDot16_v2} vs Matmul_v1{...routine=('split_k',4,'f32'),output=bf16|f32}: same;
GemmF32Out_v2{K=16,N=3,DOT=..._v2} vs Matmul_v1 tiled f32: same. The rest of the unmatched reached pins (23 ids) are by
design (RmsNorm's eps is a port: 4 ids; TopK's old cut pieces: 8 ids), named in a family test (RMSNormVectorLane(s)Cuda),
or unported (see switch-map).
Quantize's 13 pins re-derived by lowering each whole with lowering_compare, the four hand-written ones included: all 13
equal to the pins (circuit-check itself does not lower three of them: per_token width 256, 809,583 ANDs; flashinfer
width 128, 243,366; per_group absmax width 32, 102,787). Peak under 5 GB.
ScaledLinear old vs new, each of the five quantisers (int8 124,261; e4m3 absmax 926,845; ue8m0 260,829; mxf8 281,057;
flashinfer 306,640 ANDs): identical, peak 4.71 GB.

Final tests on the assembled branch: the 19 family test files, 428 passed. Tree tests (test_tree, test_boundaries, lint,
test_circuit_check_inputs, test_no_wall_clock): 113 passed, 2 failed, both in test_no_wall_clock and both on the base too
(stale ALLOWED entries under tests/adapters/vllm; KeyError 'benchmarks/inference_only'), not from this branch.

## Lines
operations/: 8,500 code lines, 2,089 numpy-reference lines, 486 sidecar lines; tests 2,205 lines. Old modules fully
replaced: 47 files, 12,189 lines; old modules with any part replaced: 93 files, 30,496 lines; body lines of the replaced
old Definitions: 5,512.

## What blocks the adapter's switch
1. operations.math Definitions have no word views (`trace.word_of` fails), so quantize/quantize.py keeps op_circuits'
   leaves; replacing them needs word views in math first.
2. The 36 reached ids above (step 6): the served all-reduce NaN form, ArgmaxStepF32's step shape, TopK's old cut pieces
   (the adapter must cut at TopK's Calls), and the unmerged families (indexer, sparse MLA, attention-flash, the MoE FFN
   composition, MtpEhZero).
3. Id renumbering at the switch: TanhBf16 is registered at v3 (op_circuits holds v1, v2); AllGather and Embedding are
   unregistered until op_circuits' ids go.
4. circuit-check writes a one-element tuple in a pin key without its comma; a tool reading keys back must handle it.

## Second pass (ASSEMBLY-2-LANE.md)
Status: steps 1, 2 and 4 done; step 3 done but for (d) nothing, (e) one counted-mask cut and (f) the builders (below).

### Step 1: merges and vocabulary
- Merged (no head had moved): lib-sample-stochastic 52db8944 (8d25f4ff0c0), lib-attention-sparse-mla 3e343187
  (deb8597b5dc), lib-attention-indexer e75eed75 (fc7541d9ed9), lib-attention-flash 3f2c5308 (29925f54b47). Conflicts
  only in lowering_compare.py; kept ours (the general `sigma:X` / `sigma(X)`). briefs/ was already absent.
- Fix: test_sample_stochastic's σ registration clears versions' negative caches (a stale miss hid TemperatureLane's σ).
- Vocabulary (a583780330d): flash head_size->width, instruction->step; mla_decode head_size->width,
  nope/rope/value_size->*_width, instruction->step; indexer rotary_width->rope_width, key_count->keys,
  tile_size->group_size; sparse_mla visible_keys->visible, block_size->tile, dot->step; stochastic
  per_thread->values_per_thread (split_count kept: `splits` is a port). Every pin kept its and/type.
- mha_prefill (0bab23c7e9f) calls SparseMlaAttentionTileScores / Values / End and flash.MergeAttentionStates: each
  piece SAME as the σ piece it replaced (dots 77225, values 42800 and 164320, end 40326, merge 185104); its
  circuit-check 5/0.

### Step 2: the attention scale
vLLM passes the softmax scale as a Python float to every kernel here (flash_attn_varlen_func softmax_scale,
flash_mla_with_kvcache softmax_scale, triton decode sm_scale); none takes it as a run-time tensor. So it is a static
wherever the old form folded it:
| form | old form | outcome |
|---|---|---|
| FlashAttention fa2 split | Fa2AttentionSplit_v2 (T=33 NS=3) | SAME 1013817 |
| FlashAttention fa3 split | AttentionSplit_v2 (T=33 PER=1) | SAME 1021020 |
| FlashAttentionRow fa3 lse | σ AttentionHeadLse_v1 (T=33) | SAME 810055 |
| FlashAttentionSplitEnd fa2 / fa3 | Fa2SplitEnd_v2 / SparseMlaSplitEnd_v2 pins | SAME 48678 |
| LutAttention / LutAttentionScale | Int8LutAttentionRow_v3 / Int8AttnScale_v2 | SAME 422924 / 13581 |
| MlaDecodeTile flashmla first / next | FlashMlaBlock_v2 | SAME 344693 / 409118 |
| MlaDecode flashmla_v32 | σ FlashMlaV32Decode_v1 | SAME 1147022 |
| MlaDecodeScore / Tile / MlaDecode triton | TritonMlaScore / Block / Decode | SAME 16144 / 687666 / 682905 |
| MlaDecodeTilePair flashmla_prefill | FlashMlaPrefillPair_v2 | not lowered: the old form alone exceeds 6.5 GB at its smallest statics (D=32, BN=16); reference and gates tests equal |
Unsplit FlashAttention (old AttentionV11/V13/SoftcapV5 took the scale word as a port) keeps the port: scale=None.
The tile folds K = scale_log2_bits(scale) into F32MulFtzConst / FmaSubRowF32FtzConst exactly as the old block did.
Sidecars: flash 28/0, mla_decode 18/0 (its flashmla two-split and flashmla_prefill roots exceed 6.5 GB and were replaced by a
partial-split root; the prefill pair stays in the tests), sparse_mla 20/0, indexer 7/0 plus LatentCacheRow bf16 alone 1/0.
Placed: `DsMlaFp8Tile` is Quantize's routine ("e4m3", "absmax", "ds_mla"), one traced QuantizeGroup (SAME as
DsMlaFp8Tile_v2 at T=32: 109940, T=128: 432116); LatentCacheRow e4m3_tiles calls it. `LatentAttentionQuery(Head)_v1`
moved to sparse_mla as `SparseMlaAttentionQuery(Head)_v1` (old DsaMqaQCuteDsl(_Head)_v1); indexer.launch no longer binds it.
Commit 88c2bfafd05.

### Step 3: blockers
- a. Done (3ad610f1b70). quantize.leaves() reads math Definitions (RintF32, ConvertF32ToS8, BitwiseAnd, IntegerSubtract,
  SignedToF32, CeilF32, LessThanF32, PowerOfTwoCeilExponentF32), and quantize_reference evaluates them with evaluate_words;
  every quantize pin kept its and/type.
- b. Settled, no code change. NCCL's FuncSum<__nv_bfloat16> is __hadd2, and the old tp_allreduce's probed NCCL tree gives
  NaN 0x7FFF. The old served AllReduce2/_v2's 0x7FC0 is aten's Bf16Add, and its captures held no NaN. AllReduce_v1 bf16
  (0x7FFF) is the engine's; the only difference is that NaN word (test_all_reduce: test_reference_is_the_served_chain_but_for_nan).
- c. Done (f5a0cf2e991). `ArgmaxIndexStep_v1` in sample/argmax: Calls of GreaterThanF32, SelectF32, SelectI32 and I32Add in
  the old order, SAME as ArgmaxStepF32_v2 (247). Pinned.
- d. Done. `ExpertFfn_v1{experts, k, scale, depth, width, routine='trtllm'}` (moe/ffn.py, cc7dfc32b81) is the router, the
  gemm1 ExpertMatmul (quantization e4m3), GatedActivation (trtllm, w13's halves up then gate), the gemm2 ExpertMatmul and
  ExpertCombine, with MoeFfnTrtllm_v1's ports in its order. Its gates equal the old kernel (the trtllm twins) at E=2, TOPK=1,
  H=I=128 (test_experts, 12 s, marked slow). Neither form lowers under 6.5 GB at those statics, the smallest the routine
  takes, so its sidecar binds nothing and says why. MtpEhZero is `EmbeddingPositionMask_v1{width}` (7cfb1ed3efb): SAME at
  H=4 (128) and H=64 (1088). Pinned.
- e. Mapped (DsaTopKMask -> TopK mask, DsaTopKMaskCounted -> TopK mask counted, DsaTopKRow -> TopK row, DsaButterflySettings
  -> GatherSettings_v1, DsaButterflyRows(Pad) -> GatherRows_v1). The Calls map one to one, so the adapter's cuts are the
  same, except one: past 40960 keys the adapter cuts the counted mask into digit-round units (dsa_topk_mask_cut), and TopK_v1
  has no such cut. DsaTopKMaskCounted_v1 still blocks; fixing it means porting that cut into TopK_v1.
- f. Partly done (cc7dfc32b81).
  - The trace-and-replay tooling is `operations/replay.py` (replay, replayed, own_gates, replay_traced, split, sub); flash,
    mla_decode, sparse_mla, math/float, math/libdevice, norm/rmsnorm and quant/quantize import it.
  - Gather is one Definition, `Gather_v1{rows, format}` (bf16, f32, e4m3, i32) over `GatherIndex_v1`, in select/gather.
    It is SAME as GatherBf16x{7, 1024, 1030, 2500}_v2, GatherF32x{5, 1100}_v2, GatherE4m3x{3, 8}_v2 and GatherI32x6_v2.
    embedding and moe/experts call it, and their pins did not change.
  - Not done: operations/ still has 53 non-reference import lines from op_circuits, all of them Definitions reused as
    pieces or as word views to lift: boolean_attention, prims, int8_exact, boolean_dsa's bit_ops and Dsa Definitions,
    boolean_dsa_norm, boolean_rope, boolean_flashmla(_prefill), boolean_sparse_mla(_split), boolean_moe,
    masked_mha_fa4/moe/trtllm_moe in libdevice, topp_stages, gumbel/sampling and the torch_* word twins. Moving them is
    porting those Definitions, not tooling. The 29 import lines in references read the old numerics as twins, which the
    assignment allows.

### Step 4: verification
- Tests: the 25 family test files, 526 passed. After step 3's last commit, the touched families (gather, experts,
  embedding, rmsnorm, math, quantize, flash, sparse_mla) passed again, 262 tests.
- Tests over 5 s: these are all `slow`, at their smallest pinned binding or the smallest statics their routine takes, so
  shrinking them would lose the oracle:
  - flash split gates 15 s x2 (the time goes to compiling, not evaluating; halving the batch saved nothing)
  - ExpertFfn 12 s
  - rmsnorm eps-input norms 9 s and 8 s
  - flash first tile 7.6 s, v32 7.4 s, folded scale piece 6.7 s
  - stochastic gumbel 8.7 s (its docstring says why)
  - expert_router trtllm reference 7.9 s
  - indexer logits_shared 7.7 s (one pinned binding)
  - quantize ds_mla tile and ue8m0 5-6 s
  - gelu_tanh 5.7 s
- circuit-check, -j 1, each sidecar under 6.5 GB, 0 failures (targets/peak GiB):
  - __init__ 0
  - math/float 34
  - math/int 28
  - math/libdevice 26 (4.46)
  - moe/combine 5
  - moe/router 15
  - moe/experts 23
  - moe/ffn 0 (see d)
  - norm/rmsnorm 42 (1.71)
  - pointwise 39
  - position/rope 8
  - quant/quantize 13 (2.63)
  - reference 31
  - sample/argmax 39
  - sample/speculative 9
  - sample/stochastic 19
  - sample/random 24
  - sample/stop 6
  - select/gather 57
  - select/topk 13
  - embedding 4
  - activation/gated 12
  - attention/mha_prefill 5
  - attention/flash 28 (2.17)
  - attention/mla_decode 18 (4.20)
  - attention/sparse_mla 20 (4.43)
  - collective/all_reduce 33
  - linear/matmul 24
  - linear/scaled_matmul 15
  - attention/indexer: 7 of 8 in the sidecar run. LatentCacheRow_v1 bf16 fails there for memory (5.90 GB peak, since the run
    carries the targets before it), and passes alone (5.34 GB).
- lowering_compare: 135/135 SAME, peak 0.85 GiB. The pairs are every reached pinned binding with an equal new pin: the
  first pass's and this pass's (p2/pairs.py, 31 new), 84 ids in all; results in p2/lc2-results.txt. AllGather_v2 was
  compared as the first pass did it: same. The two pairs no binding of it fits, the flashmla prefill tile pair and
  MoeFfnTrtllm, need more than 6.5 GB on the old side alone, so their tests compare gates with the reference instead.
- switch-map.json regenerated. Statuses: replaced 1209 (281 reached), kept 163 (37 reached, all literals), not ported 61.
  Blocks: DsaTopKMaskCounted_v1 alone (36 before this pass).
- libdesign/adapter-switch.md: for each op_circuits name the vLLM adapter uses, its file and line, the old id and statics
  there, and the new Definition, statics and ports. There are 18 exact rows (statics and ports spelled out); the adapter is
  unedited.

### Lines (non-blank, non-comment)
- operations/: 45 code files, 9,976 lines; 28 references, 2,545 lines; 30 sidecars, 556 lines.
- The 25 family test files: 2,416 lines.
- What op_circuits could now delete:
  - 93 old modules whose every Definition is replaced: 24,916 lines.
  - 24 more modules are partly replaced: 10,954 lines.
  - The bodies of the replaced Definitions: 8,437 lines.


## The switch (SWITCH-LANE.md)
Status: done (commits 8cae487c325 the switch, 5c5637f2361 the text; not pushed).
- Step 0: `vocab-raw2.txt` removed (50e68d9a440); nothing else outside library/circuits, tests/library and the
  circuit_check suite's pyproject differs from the base but the removed `briefs/`.
- Step 1: `ideal/int-a` (aba2e8f2c165) merged with no conflict (79deb067e5a).
- Baseline (adapter on op_circuits): the lane's tests pass (exit 0, about 688). Census written by
  `switch/census_plugin.py` (pytest plugin over `verity_vllm.compiler.circuit.circuit` and `epoch.circuit`):
  `switch/before-tests.json` (57 Programs: test_e2e 38, test_circuit 14, test_glm_step 5; 208 bindings),
  `switch/before-stores.json` (run-4: launches 5315, calls 16425, advice bits 1,267,200), `switch/before-run-6.json`
  (run-6: launches 667, calls 883, advice bits 21,120). run-5's close raises MemoryError under the 6.5 GB limit, alone too:
  not censused. Lowering of the before bindings (`switch/lower.py`, ports <= 2^20 bits, 240 s): partial, in
  `switch/lowered.json`; large bindings (DsaIndexerKRow D=128, DsaLatentRowFp8, logits N>=2) hit MemoryError.
- Step 2 (in progress): adapter edited onto operations (kernels/single_launch, attention, dispatch, moe, collectives,
  sampling; compiler/plan, programs, epoch, circuit). Ported into operations: `DraftEmbeddingNorm_v1` (MtpEhNorm),
  RmsNorm triton_block with registers masked in some threads only (EmbedNorm's TritonBlockRMSNorm{6144,8192,16}; test
  added against the old Definition), TopK_v1's `CUTS` (the counted mask's cut past WHOLE_MAX). Emitter: a column cut
  of a Boolean output counts its words' bits; Builder no longer overrides a port a chain already wired.
  Norm eps: a port now, the plan's f32 constant `eps` on every row (old norms took it as a static).
  SiluMul_v2 -> GatedActivation_v1 routine cuda_expf (SiluMul_v4, its Boolean twin, lowers SAME: and 5520 at I=4;
  the word v2 lowers to 5664, so word bindings compare to their Boolean twin, not to themselves).
  TokenSelect_v1 -> ArgmaxIndex_v1 reduction "tree" (the pinned v2 mapping), not `argmax.launch("greedy_sample")`'s "scan".
  More fixes found by the lane's tests: Matmul's column views of the weight as strided refs (the logits linear,
  depth 6144 x width 154880, built per-row refs and ran out of memory; now 0.8 s, 0.08 GB; test_matmul 23 passed);
  IndexerKey traced only up to width 32 (`TRACED_KEY_WIDTH`), Calls past it (width 128 traced needed > 5.7 GB);
  the Triton experts' gated activation cuts each pair of the up GEMM's output (`column_runs(o, w, 2w, pairs)`), and
  the aligner reads a cut of a whole-output call as one row (the per-token cut read the wrong elements: test_align's
  fold check caught it); FlashInfer's block FP8 linear is one kernel again (one output, `out`; the launch statics pick
  DeepGEMM at 32 rows). `operations/__init__.circuit-check.py` now binds every Definition the adapter calls
  (`_vocabulary_bindings`, 28 families), which test_kernels reads in place of op_circuits'.
  Decision: the counted mask's cut stays delegated (`topk.mask_cut` -> `op_circuits.registry.dsa_topk_mask_cut.plan`);
  porting its 539 lines and `boolean_dsa_topk_mask` is listed under what remains.
  Lane tests after the switch: 688 passed (678 in one process, test_glm_step's 10 in another: one process with both
  ends in MemoryError under 6.5 GB, the GLM step's Boolean emission peaking at 4.5 GB, 321 s). Pins moved: names and
  ports (DsaIndexerKRow -> IndexerKey, DsaMqaLogitsBlackwell -> IndexerLogits, DsaTopK* -> TopK, DsaButterflyRowsPad ->
  GatherRows, BatchedGemm -> Matmul, Accept -> SpeculativeAccept, TokenSelect -> ArgmaxIndex, Embedding ->
  TokenEmbedding), advice leaves now one bit (`advice/1`, Chosen width 1, counts in bits), constants `Const1` bits low
  first; test_align's and test_kernels' old-id checks became family maps (`FOLDED`, `FAMILIES`) with a 1:1 check of
  bindings. The advice pin `canonical + 1_384_960` holds unchanged.
- Census after (`switch/after.json`, beside `switch/before.json`; `switch/compare.py` -> `switch/cmp-tests.json`): the
  lane's tests' 57 Programs (test_e2e 38, test_circuit 14, test_glm_step 5) have equal launches, calls, applications
  and advice bits, Program by Program; every call position maps old binding -> new binding 1:1, 208 pairs, equal call
  counts. Ids and digests change by design.
- Lowering where both sides lower (ports <= 2^16 bits, 90 s; a word binding on bits by `sigma`): Accept ->
  SpeculativeAccept (329 ANDs), Fp8GroupQuantUe8m0Byte{256} -> Quantize (398,422), SiluMul_v2{256} ->
  GatedActivation cuda_expf (353,280): ANDs and type digest equal. One unequal pair is an artefact: test_circuit's
  toy kernel calls `Gemm_v2` on both sides (same id), compared as sigma against itself. The rest time out or run out of
  memory on one side (GLM sizes), so they are not compared. MultiHeadAttentionPrefill_v1{separate} against
  sigma(RaggedMhaPartsTrtllm_v1) at T=NH=1, DN=DR=DV=16: SAME (161,090 ANDs, type 1f17524e...), now a parameter of
  test_mha_prefill's lowering test. DraftEmbeddingNorm_v1{64,64,1} gives MtpEhNorm_v1{64,64,1,1e-5}'s words (new
  test in test_embedding). Library tests run: test_mha_prefill, test_embedding, test_rmsnorm, test_matmul 105 passed;
  test_topk, test_indexer, test_reference_operations 42 passed.
- Inequalities, each with its cause: norms' eps is a port (ANDs differ from the word static-EPS bindings by design);
  word bindings lower differently from Boolean ones (compared by sigma); IndexerKey past width 32 is Calls, not traced;
  ArgmaxIndex uses reduction "tree" (the pinned TokenSelect_v2 mapping). The stores (run-4, run-6) no longer close under
  6.5 GB: emission's MemoryError tracing ExpertRouterRowSelect{256,8,trtllm} whole (1,275,008 gates, 181 s, 2.1 GB
  alone) on top of the close's 3.5 GB; run-6's Program equals test_glm_step's recorded epoch (667/883/3233/21120),
  whose census is equal.
- The all-reduce NaN word: no censused Program calls the plain all-reduce (GLM's tests take the fused trtllm/mnnvl
  routes), so the difference reaches no served Program's gates here.
- Step 3a: `git grep op_circuits` in the lane's paths shows only route data the kernels read (bf16_gemm_check,
  tp_allreduce, evidence), `LIBRARIES`, `test_layout`'s allowed list and suite inputs; adapters/torch is not switched.
  READMEs and test_dsa_topk name operations.select.topk.
- Step 3b: `libdesign/op_circuits-readers.md`.
- Step 3c: the sync dry-run's last line `error: Request failed after 3 retries in 7.1s` (download.pytorch.org,
  after resolution); test_workspace_members, test_tree, test_boundaries 40 passed; `import_order.py`: "the same" (no
  new load opened).
- Remains: the counted-mask cut still delegates to `op_circuits.registry.dsa_topk_mask_cut` (port it into TopK_v1);
  DraftEmbeddingNorm's `.circuit-check.json` pins are not generated (circuit-check not run); ExpertRouterRowSelect at
  256 experts needs Calls (or a cheaper trace) for the stores to close under 6.5 GB; the lane's tests need two processes
  under 6.5 GB (the GLM step alone peaks at 4.5 GB); the Triton experts and routers, RoPE and the plain all-reduce are
  in no censused Program.

## After the merge (SWITCH-FIX-LANE.md)
Status: done (commits 70b2be4936b, 2394a7d3f6d, 0d6693494dd, 761557797bc on `ideal/lib-assembly`; not pushed).
- 1a. test_kernels' family test: the test was wrong. Integration's 9446b438ec1 (later draft passes attend to the keys
  the first pass selected, `Invocation.selected`) makes the later passes gather the step's rows only, so the library's
  GatherRows bindings now equal the old compiler's 12 one for one. The named difference `GatherRows_v1: 6` is gone;
  `ArgmaxIndex_v1: 1` stays (70b2be4936b).
- 1b. test_glm_step::test_a_later_draft_pass_attends_to_the_keys_the_first_selected: the test was wrong. It came from
  the integration branch with op_circuits' names; the attention is `SparseMlaAttention` (exact name: a prefix also
  matches SparseMlaAttentionQuery) and its cache rows the port `rows`. Behaviour as the test states: [1..8], then 8 x4,
  sources of 8 rows (2394a7d3f6d).
- 2. Memory. Saved recordings no longer reach close as served: the integration branch's whole-context configuration
  refuses them `setting-mismatch` (max_model_len 16384, num_gpu_blocks_override 8192 served). Measured by closing them
  at their served engine settings (`fix/close_mem.py`, RSS/VmSize sampled with the main thread's stack). Before the
  switch (79deb067e5a), run-4 closed in 41 s at 1.86 GB RSS, no Boolean trace at all; after it, every called
  Definition's body is built at emission (`Builder._emit` reads each callee's `gates`), so MUFU tables, the 256-expert
  router (2.1 GB transient, 1.27M gates, held twice: `specialized`'s Traced and the Body) and the rest are traced and
  held. Where the 6.5 GB went: (a) torch's import, 2.9 GB of address space (RSS 0.4 GB) that `ulimit -v` counts, through
  `replay/engine.py`'s top-level `from .observe import Observer`; now imported where a replay opens a step. (b) The
  trtllm `SparseMlaAttentionValues` of a block short of its tile viewed columns across `padded`'s concatenation, which
  `strided_view` resolved one ref a leaf: ~40 MB held per distinct key count (hundreds in run-4). Now a strided view of
  the visible rows plus the zero word: same leaves, same gates, sparse_mla sidecar 20 targets 0 failures (lowering pins
  hold); the Definition's description digest changes for partial blocks (strided runs where leaves were listed).
  Result: run-6 closes (peak VM 4.4 GB), run-4 closes (324 s, peak VM 5.1 GB, RSS 4.76 GB) under `ulimit -v 6500000`
  (0d6693494dd). The router is still traced whole; not changed (it would change the Definition).
- 3. The top-k cut not ported: porting `dsa_topk_mask_cut` (539 lines) and `boolean_dsa_topk_mask` into operations
  while op_circuits may not be touched would make a second definition, and operations already loads op_circuits in 86
  places; the adapter itself still imports `tp_allreduce` (collectives) and `bf16_gemm_check` (moe, single_launch).
  DraftEmbeddingNorm: its smallest binding lowers to ~701,597 ANDs (over the 65,536 whole budget; smaller widths are
  refused by RmsNorm's block rule), so it holds a `digests` pin, plus EmbeddingPositionMask{width=64}'s lowering pin;
  embedding sidecar 6 targets 0 failures (761557797bc).
- Tests: tests/adapters/vllm (but test_glm_step) + tests/benchmarks/serving 674 passed; test_glm_step 11 passed, alone;
  ruff clean on the touched files.

## After merging ideal/main
Status: done (merge commit 5a28963faa9 of 423f6b54bda4 on `ideal/lib-assembly`; not pushed). One conflicted file,
`adapters/vllm/verity_vllm/kernels/attention.py`; `replay/align.py` (`_joined_columns`, `_copied_box`), the tests and
`rotary`/`ragged_constants` and the indexer's draft-layer rule (`invocation.layer != len(model.layers)`) merged clean.
- Hunk 1 (Rotary): the library call `rope.RotaryEmbedding` (`rope.launch(routine="vllm", ..., is_neox=True)`, ports
  `x`, `cos_sin`) kept; ideal/main's signature `rotary(a.head_dim, True, ("query", "key"))` (head_size, is_neox) and
  `view=STRIDED` on `x` and `out` applied to it. op_circuits' `RoPE` not brought back.
- Hunk 2 (dense prefill's rotation): `rope.RotaryEmbedding` with `is_neox=False` kept; `rotary(DR, False, ("query",))`
  and STRIDED on the query's rope columns and on `q_pe` applied. `RoPEGptJV2` not brought back.
- Hunk 3 (ragged MHA): `mha_prefill.MultiHeadAttentionPrefill` and its ports (`query_nope`, `query_rope`, `key_nope`,
  `key_rope`, `value`) kept; `query_nope` read with `view=STRIDED`; the launch's constants are ideal/main's
  `ragged_constants(len(spans), longest, scale)`. `RaggedMhaPartsTrtllm` not brought back.
- Tests (each its own process, ulimit -v 6500000, slow included): tests/adapters/vllm except test_glm_step 617 passed
  (test_align among them); test_glm_step 12 passed (the new dense-prefill test among them); tests/benchmarks/serving
  59 passed; tests/test_vllm_boundary.py + tests/test_workspace_members.py 4 passed; ruff on adapters/vllm,
  library/circuits/operations, tests/adapters/vllm: clean.
- Closes at the recordings' served engine settings under the cap: run-6 380 s, peak RSS 3.82 GB (VM ~4.2 GB); run-4
  318 s, peak RSS 4.69 GB (VM ~5.0 GB).
