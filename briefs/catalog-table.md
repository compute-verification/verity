parameter value or `_v2`, and the old one is retired.

**Each file** `op_circuits/<area>/<op>.py` holds: one composite `Op_v1` with its statics (the parameters), its port
types (Core's `CircuitTemplate` ports: bit length = type width), the few inner Calls it keeps, its launch rule (the
function a kernel calls to bind the parameters from a launch, today scattered in `bf16_gemm_check`, `cuda_rmsnorm.
launch_block`, `moe.router_kernel`, `fp8_moe.launch_dot`, `tp_allreduce.covered`), and beside it its sidecar, pins and
one evaluator `numerics/<op>.py`. Template key: `Op_v1{params}` (PROTOCOL.md's descriptor key, unchanged).

| file (lines) | Definition and parameters | ports in -> out (bits) | replaces |
|---|---|---|---|
| linear/gemm.py (600) | `Gemm{K,N,B,DOT,SCHEDULE=tile/splitk(S,ALIGNED,PARTIALS)/serial_splitk/gemv/ll_dotprod(BS,VEC)/ll_splitk/skinny,OUT=bf16/f32,BIAS}` | x 16K, w 16NK, [b 16N] -> y 16N or 32N | 53 |
| linear/scaled_gemm.py (600) | `ScaledGemm{K,N,FMT=e4m3/mxf8/nvfp4/int8,G,SCALES,SWAP,DOT,IMPL=cutlass/deepgemm/flashinfer/ncp}` | xq, sx, wq, sw -> y | 57 |
| quant/quantize.py (400) | `Quantize{K,FMT,G,SCALE=absmax/ue8m0/static/1x128,SCALE_OUT=f32/byte}`, `Dequantize{FMT,...}` | x -> q, s; q, s -> x | 54 |
| norm/rmsnorm.py (500) | `RMSNorm{N,REDUCTION,RESIDUAL=none/add/add2}` | x 16N, w 16N, eps 32, [r] -> y, [r'] | 111 |
| norm/layernorm.py (150) | `LayerNorm{N,IMPL}` | x, w, b, eps -> y | 2 (filed under training) |
| activation/gated.py (250) | `GatedAct{I,ACT=silu/gelu_tanh/gelu_erf,MATH,QUANT=none/fp8_block(G,IMPL)}` | gate, up -> y or q, s | 28 |
| position/rope.py (200) | `RoPE{D,STYLE=neox/gptj,IMPL,QK_NORM}` | x, cos_sin -> y | 21 |
| attention/flash.py (700) | `FlashAttention{T,NH,KVH,D,BN,DOT,GUARD=fa2/fa3,IMPL=flash/int8_lut,SPLIT,LSE,MASKED_FROM}` + `Head` | q, k, v, scale, [softcap] -> o, [lse] | 116 |
| attention/sparse_mla.py (700) | `SparseMla{NH,DR,DV,BN,DOT,FMT=bf16/e4m3,IMPL=fa3/trtllm,SPLIT}` + `Head` | q, rows, scale -> o, lse | 54 |
| attention/mla_decode.py (500) | `MlaDecode{IMPL=flashmla/flashmla_v32/triton,...}` | q, kv, scale -> o, lse | 38 |
| attention/mha_prefill.py (300) | `MhaPrefill{IMPL=trtllm_ragged/fa4_masked,...}` | q, k, v -> o, lse | 10 |
| attention/indexer.py (400) | `IndexerQ{IMPL=triton/cutedsl}`, `IndexerK`, `LatentRow{FMT}`, `MqaLogits{CARD=sm90/sm100}` | per op | 26 |
| select/topk.py (700) | `TopK{N,K,OUT=mask/row/short_row/long_row/positions,NETWORK}` | scores -> mask or indices | 60 |
| select/gather.py (300) | `GatherRows{T,N,K,W,PAD}` (butterfly / Waksman routing) | settings, rows -> rows | 37 |
| moe/router.py (450) | `Router{E,TOPK,SCORE=softmax/sigmoid_bias,RENORM,ORDERED,IMPL=vllm/trtllm}` | logits, [bias] -> ids, weights | 36 |
| moe/experts.py (600) | `Experts{K,N,FMT=bf16/fp8_block,IMPL=triton/cutlass/trtllm/trtllm_ffn,ROUTED_WEIGHT,DOT}` | x, w, [s], ids -> y | 52 |
| collective/all_reduce.py (600) | `AllReduce{WORLD,N,ORDER,FUSED=none/residual/rmsnorm,FTZ}`, `AllGather{WORLD,N}` | parts 16N per rank, [r, w, eps] -> y, [r'] | 40 |
| embedding.py (120); moe/combine.py (120) | `Embedding{V,H,START}`; `MoeCombine{TOPK,ORDER,SHARED}` | tok 32, table -> row 16H; parts, [shared] -> y | 9; 8 |
| sample/argmax.py (300) | `Argmax{V,FMT,NAN,CHUNK}` | logits -> token 32 | 29 |
| sample/stochastic.py (600) | `Sample{V,TEMPERATURE,TOP_P=none/split/standalone,NOISE=gumbel}` | logits, noise -> token | 52 |
| sample/random.py (300) | `Philox{DIST=uniform/uniform_double/exponential,...}` | key, offset -> words | 32 |
| sample/speculative.py (350); sample/stop.py (120) | `Accept{MODE=greedy/rejection}`, `RecoveredToken`; `StopRule{W}` | drafts, target, [u] -> accepted, token; tokens -> stop bit | 20; 7 |
| pointwise.py (250) | `Pointwise{OP,FMT_IN,FMT_OUT}` (add, mul, div, square, scale row, fma, residual add) | x, [y or scalar] -> z | 58 |
| reference.py (400) | the torch adapter's reference vocabulary, also the tests' oracles | per op | 21 |
| math/{float,libdevice,int}.py (1,150) | one primitive or composite per scalar function (`F32Rint`, `NvLogf{VARIANT}`, `I64Shl`...) | words | 184 |
| training/*.py (1,500) | FA2 forward/backward, embedding backward, loss, optimizers, torch layers | per op | 111 |
| data/ (1,400) | the measured tables (`gelu_erf_table`, `glibc_pow_data`, MUFU tables) | - | - |
