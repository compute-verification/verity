from collections import Counter

from verity_vllm.program.frontend import dispatch as D
from verity_vllm.program.frontend import gemm_targets as GT


def test_dispatch_and_recognize_agree_on_every_row():
    assert not [k for k, n in Counter(r.key for r in D.ROWS).items() if n > 1]
    assert not [k for k, n in Counter((*r.key[:4], r.kernel) for r in D.ROWS if r.kernel).items() if n > 1]
    for r in D.ROWS:
        assert D.dispatch(r.arch, r.operation, r.format, r.mode, r.build) is r
        if r.kernel is not None:
            assert D.recognize(r.arch, r.kernel, r.operation, r.format, r.build) is r
        for name in r.variants + ((r.rule,) if r.rule else ()):
            D.resolve(name)


def test_the_served_kernels_are_the_rows():
    assert GT.REGISTERED["hopper"].kernels == {
        "bf16_linear": "cublas", "bf16_f32out": "cublas", "router_gemm": "cutedsl_ll_bf16", "fp8_block_linear": "flashinfer_deepgemm",
        "sparse_mla": "fa3", "sparse_mla_fp8": "flashmla", "dense_mha_prefill": "fa3", "bf16_moe_tuned_tile": "target_dot",
        "fp8_moe_tuned_tile": "triton_mma_rule", "dsa_mqa_logits": "deepgemm_hopper"}
    assert GT.REGISTERED["blackwell_ultra"].kernels == {
        "sparse_mla": "trtllm_gen", "sparse_mla_fp8": "trtllm_gen", "dense_mha_prefill": "trtllm_ragged",
        "masked_mha_prefill": "fa4_masked", "fp8_block_linear": "deepgemm_mxf8", "fp8_moe_tuned_tile": "triton_tcgen05_rule",
        "dsa_mqa_logits": "deepgemm_blackwell", "bf16_linear": "cublas", "bf16_f32out": "cublas", "fp8_moe_experts": "trtllm_moe",
        "router_gemm": "cutedsl_ll_bf16_cc10x"}
    assert not any(GT.REGISTERED[k].kernels for k in ("ampere", "ada", "blackwell_consumer", "blackwell"))
