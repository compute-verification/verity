"""verity_vllm.compiler.frontend: the vLLM half of the Torch-to-circuit translator, whose walk is the PyTorch adapter's
(`verity_torch.frontend`).

    Gate -> exactly one Value<w>.
    Composite interfaces -> ordered collections of value references.
    Commitment positions -> physical authentication locations for those values,
                            not semantic components of gate outputs.

`vllm_derive` (needs torch) derives a `Program` under the vLLM adapter's rules (`rules/`), its profiles' vocabulary
and its two served rules (`seed_rule`, `stop_rule`). The package re-exports nothing: a name is imported from the module
that defines it, and importing a module loads only what that module imports.

What the translator imports from the rest of the adapter. Its modules are those directly in this directory; `rules/`
is not counted here. Every import they make of `verity_vllm` outside this directory is one of these names, and each
name here is imported (`tests/compiler/frontend/test_frontend_adapter_imports.py`): a new one is added here with what
it is for, or done without.

    verity_vllm.base.settings                                  the declared environment, for the record of what the host set
    verity_vllm.recorder.env                                   vLLM's switches, pinned before the export imports vLLM
    verity_vllm.recorder.hooks                                 the one owner of a patch on a vLLM, torch or Triton object
    verity_vllm.dispatch.vllm_build.vllm_revision              the installed vLLM's version with its commit, for the read-back
    verity_vllm.base.options.option                            the meta inventory command's options
    verity_vllm.base.schema_ids.META_INVENTORY_SCHEMA          the meta inventory's schema id
    verity_vllm.recorder.sparse_mla                            the sparse MLA's served kernels, which the meta inventory lists
    verity_vllm.dispatch.targets                               the registered targets, which a read-back checks against
    verity_vllm.dispatch.targets.UnregisteredTarget            the refusal of a launch no target registers
    verity_vllm.dispatch.target_profile.TargetProfile          the declared target a derivation is for
    verity_vllm.dispatch.target_profile.parse_target_arg       a target named on the command line
    verity_vllm.compiler.seed_rule                             the served seed rule, which a derived Program states in gates
    verity_vllm.compiler.stop_rule                             the served length rule
    verity_torch.inputs                                        what may fill a served Program's input, for a rule's run inputs
    verity_torch.inputs.run_field                              the same, for one field a registration reads
    verity_torch.prune.kept_records                            a derivation's body in the registered compiler's form
    verity_torch.correspondence.runtime.NAMESPACE              the runtime correspondence `emit` writes: its key,
    verity_torch.correspondence.runtime.SCHEMA                 its schema id
    verity_torch.correspondence.runtime.correspondence_digest  and its digest

Of the served kernels' circuits (`op_circuits`), which the translator binds a graph's launches to:

    verity.circuits.ops.boolean.versions.boolean_function                    a derived Program's function on bits,
    verity.circuits.ops.boolean.versions.NoBooleanVersion                    why a word Definition has no Boolean version,
    verity.circuits.ops.boolean.versions.sigma_check                         and the check of bits against σ of the words
    op_circuits.numerics.fa3_model                          FlashAttention-3's CPU model, a target's FA3 tile
    op_circuits.registry.prims                              the B1 profile's primitives, a target's steps,
    op_circuits.registry.b1                                 and its composites; both name the registry's version
    op_circuits.registry.dense                              the elementwise, reduction and activation Definitions
    op_circuits.registry.gemm_bias                          the linear with a bias
    op_circuits.registry.cuda_rmsnorm                       the CUDA RMSNorm kernels
    op_circuits.registry.value_inputs                       the Definitions that take a program value as input
    op_circuits.registry.attention_vocab                    FlashAttention's launch rules for `Check_inf`,
    op_circuits.registry.fa2_check_inf                      FA2's attention chain,
    op_circuits.registry.fa3_check_inf                      FA3's,
    op_circuits.registry.fa2_softcap                        FA2's with logit soft-capping,
    op_circuits.registry.hopper.Fa3InvSum                   and FA3's softmax finalize
    op_circuits.registry.fp8                                the FP8 linear,
    op_circuits.registry.fp8_vocab                          which blockwise GEMM a scale construction binds,
    op_circuits.registry.nvfp4                              and the NVFP4 linear
    op_circuits.registry.moe                                the fused-MoE block's expert GEMMs,
    op_circuits.registry.fp8_moe                            in FP8 on Hopper,
    op_circuits.registry.fp8_moe_experts                    and with the expert index as a value
    op_circuits.registry.bf16_gemm_check.LL_MAX_M           the bf16 GEMM's largest M on its low-latency path,
    op_circuits.registry.bf16_gemm_check.dispatch_sm90      and the router GEMM's tiers on cc 9.0, `ROUTER_TIERS`' entry
    op_circuits.registry.bf16_gemm_check.dispatch_sm100f    and on the cc 10.x family
    op_circuits.registry.dsa                                the DSA indexer's logits, by the kernel a target registers
    op_circuits.evidence.entry                              the capture runs a target record cites, by property and compute capability
    op_circuits.registry.b1_tp2.AllReduce                   the TP collectives' Definitions, for `collective_kinds`:
    op_circuits.registry.b1_tp2.AllReduce2                  the all-reduces,
    op_circuits.registry.b1_tp2.AllGather                   the all-gathers,
    op_circuits.registry.b1_tp2.AllGather2
    op_circuits.registry.b1_tp2.EmbeddingShard              the embedding shard,
    op_circuits.registry.b1_tp2.all_reduce                  the all-reduce and all-gather bound for a world size,
    op_circuits.registry.b1_tp2.all_gather
    op_circuits.registry.tp_allreduce.AllReduceCustom       and the served all-reduces by kernel
    op_circuits.registry.tp_allreduce.AllReduceMnnvl
    op_circuits.registry.tp_allreduce.AllReduceMultimem
    op_circuits.registry.tp_allreduce.AllReduceNcclTree
    op_circuits.registry.tp_allreduce.AllReduceRmsNormMnnvl
    op_circuits.registry.tp_allreduce_ring.AllReduceNcclRing
    op_circuits.registry.tp_allreduce_trtllm.AllReduceRmsNormTrtllm
    op_circuits.registry.tp_allreduce_trtllm.AllReduceTrtllm
    op_circuits.registry.b1_tp2.allreduce_order             the all-reduce's hop order, for `export_ops`
    op_circuits.registry.sampling.bit_at                    a word's bit, which `seed_rule` states the seed in
    op_circuits.registry.stop_rule                          where a request's output stops, for `stop_rule`,
    op_circuits.registry.stop_check                         and the check of a request's length
    op_circuits.registry.prims.I32                          the 32-bit word of a request's ids and lengths, for `stop_rule`
    op_circuits.registry.topp_geometry.registered_splits    the registered top-p split count, for `vllm_meta`

Of vLLM itself, the modules that turn a graph into a Program make one read, and a guarded one: `targets` and
`target_profile` import `gemm_targets`, whose `vllm_tuned_gemm_arch_family` asks vLLM's own function where vLLM imports
and answers by the pinned revision's rule where it does not. The modules that stand a vLLM model up for the export
(`export_compat`, `export_ops`, `vllm_meta`) import vLLM inside the functions that need it.
"""
