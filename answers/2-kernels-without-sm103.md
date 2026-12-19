# 2. Which of the wheel's kernels have no image a B300 can run

Read from the cubins in the wheel's shared objects (`cuobjdump -xelf all`, then each cubin's function symbols), on
`vcf-b300-cc-1` in `venv312` (vLLM 0.28.1rc1.dev472+gd9105ea80, torch 2.13.0+cu129, device capability (10, 3)). Runs
r20261219-051050-3283 and r20261219-051532-7bfb, one card, 3 minutes each.

**No shared object holds an `sm_103` or `sm_103a` cubin.** A B300 loads the plain `sm_100` cubins; a kernel that exists
only in an `sm_100a` cubin has no image on it. The table below is every such kernel, by library.

**How far this is checked:** it is inferred from the cubins. Only `cooperative_topk` has been seen to raise on the
node. I did not call the others: `dir(torch.ops._C)` lists 18 ops, none of them the top-k (ops register lazily), so a
call-each-op sweep needs each op's arguments by hand.

**What 6f04's serving says:** full GLM-5.3 FP8 at TP8 serves on these cards with the top-k replaced and nothing else
of the wheel's rebuilt. So on the FP8 path the top-k is the only `sm_100a`-only kernel that is reached without a
fallback. `fp32_router_gemm_kernel` and `fused_a_gemm_kernel` are in the list and belong to this model family: whether
vLLM skips them on capability 10.3 or never selects them, I have not looked. Not known; reading where
`sparse_attn_indexer.py` and the MoE router choose them would settle it.

Counts are symbols (template instances), not ops.

~~~text

_C_stable_libtorch: cubins for sm_100, sm_100a, sm_120, sm_120a, sm_86, sm_90, sm_90a; symbols in sm_100: 1510; in sm_100a only: 343
     4  (mangled) MainloopSm100ArrayTmaUmmaWarpSpecializedBlockScaled
    20  (mangled) MainloopSm100TmaUmmaWarpSpecialized
     6  (mangled) MainloopSm100TmaUmmaWarpSpecializedBlockScaled
     1  (mangled) MainloopSm120ArrayTmaWarpSpecializedBlockScaled
     2  __get_group_gemm_starts
     2  __mxfp4_get_group_gemm_starts
     1  compute_arg_sorts
     2  compute_batched_moe_data
     1  compute_expert_blockscale_offsets
     1  compute_expert_offsets
     2  compute_problem_sizes
     2  compute_problem_sizes_from_expert_offsets
    34  cutlass::device_kernel
   173  fp32_router_gemm_kernel
    32  fused_a_gemm_kernel
     2  get_group_gemm_starts
     1  vllm::concat_and_cache_nvfp4_ds_mla_kernel
     3  vllm::cooperative::cooperative_topk_cs16
     3  vllm::cooperative::cooperative_topk_cs2
     3  vllm::cooperative::cooperative_topk_cs4
     3  vllm::cooperative::cooperative_topk_cs8
     1  vllm::cp_gather_and_upconvert_nvfp4_kv_cache_kernel
    20  vllm::cvt_fp16_to_fp4
     2  vllm::cvt_fp16_to_fp4_sf_major
    16  vllm::mxfp4_cvt_fp16_to_fp4
     4  vllm::reshape_and_cache_nvfp4_kernel
     2  vllm::silu_mul_cvt_fp16_to_fp4

_moe_C_stable_libtorch: cubins for sm_100, sm_120, sm_120a, sm_75, sm_80, sm_86, sm_89, sm_90; symbols in sm_100: 1567; in sm_100a only: 0

_flashmla_C: cubins for sm_100, sm_90a; symbols in sm_100: 46; in sm_100a only: 0

_flashmla_extension_C: cubins for sm_100, sm_90a; symbols in sm_100: 8; in sm_100a only: 0

_flashkda_C: cubins for sm_100a, sm_120a, sm_90a; symbols in sm_100: 0; in sm_100a only: 116
   112  (mangled) _flash_kda_fwd_recurrence
     4  _flash_kda_fwd_prepare

_qutlass_C: cubins for sm_100a; symbols in sm_100: 0; in sm_100a only: 26
     2  (mangled) MainloopSm100TmaUmmaWarpSpecialized
    10  (mangled) MainloopSm100TmaUmmaWarpSpecializedBlockScaled
    14  (mangled) _ZN7cutlass6KernelINS_4gemm6kernel11Gemm
~~~

`cumem_allocator`, `fs_io_C`, `spinloop` and `_rust_tool_parser` hold no device code. The NVFP4 and MXFP4 kernels and
the `Sm100` CUTLASS GEMMs are FP4 paths, which an FP8 checkpoint does not take. `_flashkda_C` and `_qutlass_C` have
no plain `sm_100` cubin at all.
