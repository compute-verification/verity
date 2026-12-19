# The settled vocabulary of `library/circuits/operations` (ideal/lib-assembly)

Statics are lowercase full words; values lowercase snake_case nouns (or ints, bools, None, a bound Definition, a tuple).
Names never enter a gate digest; every rename below was re-pinned and each pin's `and` and `type` checked unchanged.

## Shared names (one spelling per concept)
| static | meaning | values | used by |
|---|---|---|---|
| `depth` | a product's inner length (was k / K) | int | Matmul, MatmulRow, ScaledMatmul*, ExpertMatmul*, ReferenceDot, ReferenceLinear |
| `width` | a row's length; a matmul's outputs (was n / N / outputs) | int | Matmul, ScaledMatmul, ExpertMatmul, Pointwise, RmsNorm, ArgmaxIndex, AllReduce, TokenEmbedding, Quantize, rope, reference |
| `bias` | a bias port is added (was biased) | bool | Matmul, MatmulRow, ScaledMatmul, ReferenceLinear |
| `step` | the k-step Definition of a product chain (was dot) | a Boolean k-step Definition, or "fma"/"mul_add" where a step is an FFMA/FMUL+FADD | Matmul*, ScaledMatmul*, ExpertMatmul*, MultiHeadAttentionPrefill* |
| `depth_tile` | the K tile a fresh chain covers (was k_tile) | int | ExpertMatmul, ExpertMatmulElement, ExpertMatmulTile |
| `group_size` | words per scale group | int or None | ScaledMatmul, ExpertMatmul, Quantize, Dequantize |
| `routine` | which code computes it (the code family) | per Definition, e.g. "tiled", ("split_k", ...), "triton", "trtllm", "cuda", "cuda_expf", "correctly_rounded", "flash_attention_4", "vllm", "inductor" | every operation with more than one code path |
| `format` | the operand word format | "bf16", "f32", "e4m3", "e2m1", "int8", "mxf8", "nvfp4", "ue8m0" (scale_format) | ScaledMatmul, ExpertMatmul, Quantize, Pointwise, ArgmaxIndex, reference |
| `flush_to_zero` | subnormals flush to signed zero (FTZ) (was flush_subnormals in the all-reduce) | bool | math compares/ceil/MulConstantF32, AllReduce, AllReduceElement |
| `quantization` | the output's own quantiser, None for none | None, "e4m3", ... | GatedActivation, ExpertMatmul, ScaledLinear |
| `rows` | a table's or a cut's rows (was vocabulary in ReferenceEmbedding) | int | TokenEmbedding, ReferenceEmbedding, GatherRows, CreditedLinearInput |
| `k` | a top-k count (only that meaning) | int | TopK, GatherRows, ExpertRouter, ExpertCombine |
| `keys` | attention / top-k key count | int | TopK, MultiHeadAttentionPrefill, ReferenceAttention |
| `world` | ranks | int | AllReduce, AllGather |
| `scale_order` | which scale multiplies first | "activation_first", "weight_first", None | ScaledMatmul*, ExpertMatmul* |

Tuple-valued statics remain (a circuit-language limit: a static is one value, so a structured choice is a tuple):
Matmul's `routine` (("split_k", splits, workspace[, align, tile]), ("lanes", lanes, vector, math),
("cluster_split_k", splits, tile, warps)); AllReduce's `order` and `fusion`; RotaryEmbedding's `norm`.

Renamed Definitions: `TanhBfloat16_v1` -> `TanhBf16_v3` (v1 and v2 are the old registry's `TanhBf16`; renumber to v1 when
op_circuits goes). `ArgmaxIndex_v1` stays (`Argmax_v1` is verity/circuits/ops/rows.py's). Files: linear/gemm.py ->
linear/matmul.py, linear/scaled_gemm.py -> linear/scaled_matmul.py (with their references, sidecars, pins, tests).

Left as is, noted: `F32ToBf16Satfinite_v1` lives in moe/experts.py (a conversion; belongs in math as a
ConvertF32ToBf16 routine once its digest is checked there); `reference_numpy.py` (not `<op>_reference.py`).
`scale_order` ("activation_first" | "weight_first", None where the routine fixes it): which operand's scale multiplies
the accumulator first, in ScaledMatmul and ExpertMatmul (ExpertMatmul's was the bool swap_operands).

## Gradients (beside their operations)
There is no training area: a backward pass lives beside its operation, as `<operation>_backward.py` with
`<Operation>Backward_v1` and its parts `<Operation>Backward<Part>_v1`; a forward is the operation's own name, with no
"Forward".

| static | meaning | values | used by |
|---|---|---|---|
| `contraction` | nvcc's contraction of a multiply and an add (was math) | "fma", "mul_add" | GatedActivationBackward*, AdamWStep |
| `aggregation` | how a loss folds its rows (was reduction) | "mean", "sum" | NegativeLogLikelihood, NegativeLogLikelihoodBackward |
| `splits` | the CTAs a column is split over (was blocks) | int | RmsNormBackwardWeight |
| `routine` "aten" | PyTorch's eager ATen kernel | "aten" | RmsNorm, RotaryEmbeddingHead |
| `operation` | a warp's butterfly fold | "add", "max" | WarpReduceF32 |

- One softmax: `Softmax_v1{width}` (softmax.py) is torch's warp kernel up to 2048 words and its block kernel from 12256
  words on a multiple of 4; the widths between are refused. `SoftmaxBackward_v1{width}` (softmax_backward.py) is its
  warp backward. Eager attention's rows and the stochastic sampler call these.
- One warp reduction: `WarpReduceF32_v1{operation}` (math/float.py); `fmaxf` is math/float.py's.
- Epsilon is an input port in LayerNorm and in RmsNorm's "aten" routine, and a static elsewhere: different by design
  (aten reads it at run time).
- `FlashAttentionHead_v1` (a causal head of queries, with lse) and `FlashAttention_v1` (one decode row a head) are two
  operations: q's role differs.
- Renamed: TokenEmbeddingGradient* -> TokenEmbeddingBackward*; CrossEntropyRowBackward, TileBackward, ElementBackward,
  Targets -> CrossEntropyBackwardRow, Tile, Element, Targets; NllLoss -> NegativeLogLikelihood, NllLossBackward ->
  NegativeLogLikelihoodBackward; RmsNormWeightGradient{rows, blocks} -> RmsNormBackwardWeight{rows, splits};
  SiluBackward* -> GatedActivationBackward*; RmsNormForward -> RmsNorm{routine="aten"}; RotaryEmbeddingForward ->
  RotaryEmbeddingHead{routine="aten"} (its bf16 part RotaryEmbeddingHeadBf16); RotaryEmbeddingBackward ->
  RotaryEmbeddingHeadBackward; CausalAttention* -> FlashAttentionHead* and EagerAttention*; SoftmaxWarpBackward ->
  SoftmaxBackward; WarpReduceMax, WarpReduceSum -> WarpReduceF32{operation}.
- Left, noted: `reduction` stays AllReduce's (the word format of a sum) and ArgmaxIndex's, serving names; launch
  keywords keep aten's own `reduction` (1 mean, 2 sum). Matmul's `step` takes "fma"/"mul_add" for the same choice
  `contraction` names.

## Every Definition and its statics (values: those its pins bind)
- `GatedActivationElement_v1` (activation.gated)
  - `activation`: pinned at 'gelu_erf', 'gelu_tanh', 'silu'
  - `routine`: pinned at 'correctly_rounded', 'cuda', 'cuda_expf'
  - `gated`: pinned at False, True
- `GatedActivationElementF32_v1` (activation.gated)
  - `activation`: pinned at 'silu'
  - `routine`: pinned at 'triton'
- `GatedActivationElementE4m3_v1` (activation.gated)
  - `activation`: pinned at 'silu'
  - `routine`: pinned at 'trtllm'
- `GatedActivationGroupE4m3_v1` (activation.gated)
  - `activation`
  - `routine`
  - `quantization`
- `GatedActivationGroup_v1` (activation.gated)
  - `activation`
  - `routine`
  - `quantization`
- `GatedActivation_v1` (activation.gated)
  - `width`: pinned at 1, 8
  - `activation`: pinned at 'gelu_erf', 'gelu_tanh', 'silu'
  - `routine`: pinned at 'correctly_rounded', 'cuda', 'cuda_expf'
  - `gated`: pinned at False, True
  - `quantization`: pinned at None
- `MultiHeadAttentionPrefillTile_v1` (attention.mha_prefill)
  - `routine`: pinned at 'flash_attention_4', 'trtllm'
  - `visible`: pinned at 1
  - `first`: pinned at False
  - `tile`: pinned at 128
  - `scale`: pinned at 0.0625
- `MultiHeadAttentionPrefillRow_v1` (attention.mha_prefill)
  - `routine`
  - `value_width`
  - `scale`
  - `lse`
- `MultiHeadAttentionPrefillHead_v1` (attention.mha_prefill)
  - `routine`
  - `keys`
  - `nope_width`
  - `rope_width`
  - `value_width`
  - `tile`
  - `step`
  - `scale`
  - `lse`
- `MultiHeadAttentionPrefill_v1` (attention.mha_prefill)
  - `routine`
  - `context`
  - `keys`
  - `heads`
  - `nope_width`
  - `rope_width`
  - `value_width`
  - `tile`
  - `step`
  - `scale`
  - `lse`
  - `rope_layout`
- `AllReduceElement_v1` (collective.all_reduce)
  - `world`: pinned at 2, 4, 8
  - `reduction`: pinned at 'bf16', 'f32', 'lamport'
  - `tree`: pinned at (((((((0,1),2),3),4),5),6),7), ((((((0,(1,2)),3),5),6),4),7), (((0,1),(2,3)),((4,5),(6,7))), (0,(1,(2,(3,(4,(5,(6,7))))))), (0,(1,(2,3))), (0,1), (2,(0,(3,1)))
  - `flush_to_zero`: pinned at False, True
  - `shot`: pinned at 'one_shot', 'two_shot', None
- `AllReduce_v1` (collective.all_reduce)
  - `world`: pinned at 2, 4, 8
  - `width`: pinned at 1, 2, 8
  - `reduction`: pinned at 'bf16', 'f32', 'lamport'
  - `order`: pinned at ((1,(((((((0,1),2),3),4),5),6),7))), ((2,(0,1))), ((8,(((((((0,1),2),3),4),5),6),7))), ((8,((((((0,(1,2)),3),5),6),4),7))), ((8,(((0,1),(2,3)),((4,5),(6,7))))),
  - `flush_to_zero`: pinned at False, True
  - `shot`: pinned at 'one_shot', 'two_shot', None
  - `fusion`: pinned at 'residual', ('residual',32,2), ('residual',32,3), None
- `AllGather_v1` (collective.all_reduce)
  - `world`: pinned at 2
  - `width`: pinned at 2
  - `tail`: pinned at None
- `TokenEmbedding_v1` (embedding)
  - `rows`: pinned at 1100, 16, 64
  - `width`: pinned at 16, 2
  - `start`: pinned at 16, None
- `MatmulRow_v1` (linear.matmul)
  - `depth`: pinned at 16, 32, 40
  - `step`: pinned at AmpereBF16TcDot16_v3, HopperBF16WgmmaDot16_v3, HopperTf32WgmmaDot8_v2
  - `output`: pinned at 'bf16', 'f32'
  - `bias`: pinned at False, True
- `Matmul_v1` (linear.matmul)
  - `depth`: pinned at 16, 32
  - `width`: pinned at 2, 3
  - `batch`: pinned at None
  - `step`: pinned at HopperBF16WgmmaDot16_v2, HopperBF16WgmmaDot16_v3, HopperTf32WgmmaDot8_v2
  - `routine`: pinned at 'tiled'
  - `output`: pinned at 'f32'
  - `bias`: pinned at False
- `CreditedLinearInput_v1` (linear.matmul)
  - `width`: pinned at 64
  - `rows`: pinned at 1
- `CreditedLinearOutput_v1` (linear.matmul)
  - `width`: pinned at 2048
  - `row_width`: pinned at 64
- `ScaledMatmulAccumulator_v1` (linear.scaled_matmul)
  - `depth`: pinned at 32, 64
  - `step`: pinned at BlackwellE4m3QmmaDot32_v2, HopperE4m3QgmmaDot32_v2
- `ScaledMatmulElement_v1` (linear.scaled_matmul)
  - `depth`: pinned at 128, 32, 64
  - `format`: pinned at 'e4m3', 'mxf8', 'nvfp4'
  - `group_size`: pinned at 128, 16, 32, None
  - `scales`: pinned at 'block', 'rows', 'tensor'
  - `scale_order`: pinned at 'activation_first', 'weight_first', None
  - `step`: pinned at BlackwellE4m3QmmaDot32_v2, BlackwellNvf4OmmaDot64_v2, E4m3Mxf8Dot32_v2, HopperE4m3QgmmaDot32_v2
  - `bias`: pinned at False, True
- `ScaledMatmulTile_v1` (linear.scaled_matmul)
  - `depth`
  - `group_size`
  - `step`
- `ScaledMatmul_v1` (linear.scaled_matmul)
  - `depth`: pinned at 32, 64
  - `width`: pinned at 2
  - `format`: pinned at 'e4m3', 'int8', 'nvfp4'
  - `group_size`: pinned at 16, 32, None
  - `scales`: pinned at 'block', 'channel', 'rows', 'tensor'
  - `scale_order`: pinned at 'activation_first', None
  - `step`: pinned at BlackwellNvf4OmmaDot64_v2, BlackwellS8ImmaDot32_v2, HopperE4m3QgmmaDot32_v2
  - `bias`: pinned at False
  - `groups`: pinned at None
- `ScaledLinear_v1` (linear.scaled_matmul)
  - `depth`
  - `width`
  - `format`
  - `group_size`
  - `scales`
  - `scale_order`
  - `step`
  - `bias`
  - `quantization`
- `SubtractF32_v1` (math.float)
  - `nan`: pinned at 'canonical', 'gpu'
- `FmaF32_v1` (math.float)
  - `routine`: pinned at 'round_down'
  - `nan`: pinned at 'canonical', 'gpu'
- `AddZeroF32_v1` (math.float): no statics
- `MulConstantF32_v1` (math.float)
  - `constant`: pinned at 1069066811
  - `flush_to_zero`: pinned at False, True
- `MulWideF32_v1` (math.float): no statics
- `MulF64_v1` (math.float): no statics
- `DivisionScaleF32_v1` (math.float): no statics
- `GreaterThanF32_v1` (math.float): no statics
- `GreaterOrEqualUnorderedF32_v1` (math.float): no statics
- `LessThanF32_v1` (math.float)
  - `flush_to_zero`: pinned at True
- `CompareZeroF32_v1` (math.float)
  - `comparison`: pinned at 'greater', 'not_equal'
  - `flush_to_zero`: pinned at True
- `MaxF32_v1` (math.float): no statics
- `SqrtF32_v1` (math.float): no statics
- `CeilF32_v1` (math.float)
  - `flush_to_zero`: pinned at True
- `RintF32_v1` (math.float): no statics
- `ConvertF32ToS8_v1` (math.float)
  - `routine`: pinned at 'toward_zero'
- `ConvertF32ToI64_v1` (math.float)
  - `routine`: pinned at 'toward_zero'
- `ConvertF32ToU32LowByte_v1` (math.float)
  - `routine`: pinned at 'toward_zero'
- `ConvertF64ToU32_v1` (math.float)
  - `routine`: pinned at 'nearest_even_saturate'
- `ConvertF16ToF32_v1` (math.float): no statics
- `ConvertF32ToF16_v1` (math.float)
  - `routine`: pinned at 'nearest_even'
- `ConvertF32ToBf16_v1` (math.float)
  - `routine`: pinned at 'nearest_even', 'nearest_even_saturate'
- `ConvertE8m0ToBf16_v1` (math.float)
  - `routine`: pinned at 'cuda', 'shift'
- `ConvertF32ToOrderKey_v1` (math.float): no statics
- `ConvertOrderKeyToF32_v1` (math.float): no statics
- `PowerOfTwoCeilF32_v1` (math.float): no statics
- `PowerOfTwoCeilExponentF32_v1` (math.float): no statics
- `IsNanBf16_v1` (math.float): no statics
- `BitwiseXor_v1` (math.int)
  - `width`: pinned at 1, 32
- `BitwiseXor3_v1` (math.int)
  - `width`: pinned at 16, 32, 8
- `BitwiseAnd_v1` (math.int)
  - `width`: pinned at 32, 64
- `BitwiseSelect_v1` (math.int)
  - `width`: pinned at 1, 64, 8
- `IntegerAdd_v1` (math.int)
  - `width`: pinned at 64
- `IntegerSubtract_v1` (math.int)
  - `width`: pinned at 32
- `IntegerMultiply_v1` (math.int)
  - `width`: pinned at 32
- `SignedDivide_v1` (math.int)
  - `width`: pinned at 32
- `SignedRemainder_v1` (math.int)
  - `width`: pinned at 32
- `SignedLessOrEqual_v1` (math.int)
  - `width`: pinned at 64
- `UnsignedGreaterOrEqual_v1` (math.int)
  - `width`: pinned at 32
- `ShiftLeft_v1` (math.int)
  - `width`: pinned at 64
- `ArithmeticShiftRight_v1` (math.int)
  - `width`: pinned at 64
- `SignedToF32_v1` (math.int)
  - `width`: pinned at 32, 64, 8
- `ZeroExtend_v1` (math.int)
  - `width`: pinned at 8
  - `out_width`: pinned at 16, 64
- `Truncate_v1` (math.int)
  - `width`: pinned at 64
  - `out_width`: pinned at 8
- `SignedNarrow_v1` (math.int)
  - `width`: pinned at 64
  - `out_width`: pinned at 32
- `PackBytes_v1` (math.int): no statics
- `TableIndex_v1` (math.int): no statics
- `ExpF32Reduction_v1` (math.libdevice): no statics
- `ExpF32Scale_v1` (math.libdevice): no statics
- `ExpF32_v1` (math.libdevice)
  - `routine`: pinned at 'correctly_rounded', 'cuda_expf'
- `Exp2F32Reduction_v1` (math.libdevice): no statics
- `Exp2F32Scale_v1` (math.libdevice): no statics
- `Exp2F32_v1` (math.libdevice)
  - `routine`: pinned at 'cuda_exp2f', 'ex2_approx', 'polynomial'
- `LogF32_v1` (math.libdevice)
  - `routine`: pinned at 'correctly_rounded', 'cuda_logf', 'cuda_logf_no_flush', 'cuda_logf_quiet_nan'
- `SpecialFunctionLog2F32_v1` (math.libdevice): no statics
- `SpecialFunctionLog2MantissaF32_v1` (math.libdevice): no statics
- `Log2F32_v1` (math.libdevice)
  - `routine`: pinned at 'cuda_log2f', 'special_function'
- `ReciprocalF32_v1` (math.libdevice)
  - `routine`: pinned at 'cuda_fdividef'
- `TanhF32_v1` (math.libdevice)
  - `routine`: pinned at 'correctly_rounded'
- `TanhBf16_v3` (math.libdevice)
  - `routine`: pinned at 'correctly_rounded'
- `SigmoidF32_v1` (math.libdevice)
  - `routine`: pinned at 'cuda_accurate', 'tanh_approx'
- `ExpDifferenceF32_v1` (math.libdevice)
  - `routine`: pinned at 'triton'
- `SqrtF32ToBf16_v1` (math.libdevice): no statics
- `PowHalfF64_v1` (math.libdevice)
  - `routine`
- `Exp2Table_v1` (math.libdevice): no statics
- `ExpertCombineElement_v1` (moe.combine)
  - `k`: pinned at 8
  - `routine`: pinned at 'trtllm', 'vllm'
- `ExpertCombine_v1` (moe.combine)
  - `k`: pinned at 8
  - `width`: pinned at 8
  - `routine`: pinned at 'vllm'
- `SharedExpertCombineElement_v1` (moe.combine)
  - `scale`: pinned at 1.8
- `SharedExpertCombine_v1` (moe.combine)
  - `width`: pinned at 8
  - `scale`: pinned at 1.8
- `ExpertMatmulRow_v1` (moe.experts)
  - `experts`: pinned at 2, 3
  - `depth`: pinned at 1, 16, 2, 64
  - `format`: pinned at 'bf16', 'e4m3', 'f32'
- `ExpertMatmulElement_v1` (moe.experts)
  - `experts`: pinned at 2, None
  - `depth`: pinned at 128, 16, 64
  - `format`: pinned at 'bf16', 'e4m3'
  - `routine`: pinned at 'triton', 'trtllm'
  - `routed_weight`: pinned at False, True
  - `step`: pinned at BlackwellE4m3QmmaDot32_v2, HopperBF16WgmmaDot16_v2, HopperE4m3MmaV2Dot32_v2, None
  - `group_size`: pinned at 128, 32, None
  - `depth_tile`: pinned at 128, 32, None
  - `scale_order`: pinned at 'activation_first', 'weight_first', None
- `ExpertMatmulTileE4m3_v1` (moe.experts): no statics
- `ExpertMatmulElementF32_v1` (moe.experts)
  - `depth`: pinned at 128
- `ExpertMatmulGroupE4m3_v1` (moe.experts): no statics
- `F32ToBf16Satfinite_v1` (moe.experts): no statics
- `ExpertMatmulTile_v1` (moe.experts)
  - `experts`: pinned at 3
  - `depth`: pinned at 64
  - `group_size`: pinned at 32, 64
  - `depth_tile`: pinned at 32
  - `scale_order`: pinned at 'activation_first', 'weight_first'
  - `step`: pinned at HopperE4m3MmaV2Dot32_v2
  - `first`: pinned at False
  - `last`: pinned at False, True
- `ExpertMatmul_v1` (moe.experts)
  - `experts`: pinned at 2, None
  - `depth`: pinned at 128, 16, 64
  - `width`: pinned at 1, 2
  - `format`: pinned at 'bf16', 'e4m3'
  - `routine`: pinned at 'triton'
  - `routed_weight`: pinned at False, True
  - `step`: pinned at BlackwellE4m3QmmaDot32_v2, HopperBF16WgmmaDot16_v2, HopperE4m3MmaV2Dot32_v2
  - `group_size`: pinned at 128, 32, None
  - `depth_tile`: pinned at 128, 32, None
  - `scale_order`: pinned at 'activation_first', 'weight_first', None
  - `quantization`: pinned at None
- `ExpertRouterRowShift_v1` (moe.router)
  - `experts`: pinned at 8
  - `values_per_thread`: pinned at 4
- `ExpertRouterRowNormalize_v1` (moe.router)
  - `experts`: pinned at 8
  - `values_per_thread`: pinned at 4
- `ExpertRouterRowRenormalize_v1` (moe.router)
  - `k`: pinned at 2
- `ExpertRouterElementIn_v1` (moe.router)
  - `routine`: pinned at 'cuda_tanhf', 'mufu_tanh'
- `ExpertRouterElementMid_v1` (moe.router): no statics
- `ExpertRouterElementOut_v1` (moe.router)
  - `routine`: pinned at 'cuda_tanhf', 'mufu_tanh'
- `ExpertRouterRowSelect_v1` (moe.router)
  - `experts`: pinned at 8
  - `k`: pinned at 2
  - `score`: pinned at 'sigmoid_bias', 'softmax'
  - `scale`: pinned at 2.5, None
  - `routine`: pinned at 'trtllm', 'vllm', 'vllm_block', 'vllm_warp'
- `ExpertRouterElement_v1` (moe.router)
  - `routine`: pinned at 'cuda_tanhf', 'mufu_tanh'
- `ExpertRouter_v1` (moe.router)
  - `experts`: pinned at 8
  - `k`: pinned at 2
  - `score`: pinned at 'sigmoid_bias'
  - `renormalize`: pinned at True
  - `scale`: pinned at 2.5
  - `routine`: pinned at 'trtllm'
  - `values_per_thread`: pinned at None
- `RmsNormScaleGates_v1` (norm.rmsnorm)
  - `routine`: pinned at 'cuda', 'triton'
- `RmsNormElement_v1` (norm.rmsnorm)
  - `routine`: pinned at 'cuda', 'triton'
- `RmsNormElementRow_v1` (norm.rmsnorm)
  - `width`: pinned at 16, 8
  - `routine`: pinned at 'cuda', 'triton'
- `RmsNormDecode_v1` (norm.rmsnorm): no statics
- `RmsNormApply_v1` (norm.rmsnorm)
  - `width`: pinned at 8
  - `residual`: pinned at 'add', None
- `RmsNormSquare_v1` (norm.rmsnorm): no statics
- `RmsNormSquareAccumulate_v1` (norm.rmsnorm): no statics
- `RmsNormEightSquares_v1` (norm.rmsnorm): no statics
- `RmsNormLane_v1` (norm.rmsnorm)
  - `width`: pinned at 1, 4, 8
  - `summation`: pinned at 'chain', 'pairs'
  - `residual`: pinned at 'add', None
- `RmsNormLanes_v1` (norm.rmsnorm)
  - `width`: pinned at 16
  - `routine`: pinned at 'cuda_scalar', 'cuda_vector', 'triton_chunked'
  - `block`: pinned at 1024, 16, 2, 4
  - `warps`: pinned at 4, None
  - `residual`: pinned at 'add', None
- `RmsNormWarp_v1` (norm.rmsnorm)
  - `lanes`: pinned at 16, 2, 4
  - `shuffle`: pinned at 'down', 'xor'
- `RmsNormWarps_v1` (norm.rmsnorm)
  - `threads`: pinned at 16, 2, 4
  - `shuffle`: pinned at 'down', 'xor'
- `RmsNormEps_v1` (norm.rmsnorm)
  - `width`: pinned at 16
  - `routine`: pinned at 'cuda', 'triton'
- `RmsNormVariance_v1` (norm.rmsnorm)
  - `width`: pinned at 16
  - `warps`: pinned at 1
  - `routine`: pinned at 'cuda', 'triton'
- `RmsNormRegisterSquares_v1` (norm.rmsnorm): no statics
- `RmsNormRegisterSquareAccumulate_v1` (norm.rmsnorm): no statics
- `RmsNormBlockScale_v1` (norm.rmsnorm)
  - `width`: pinned at 128
- `RmsNormBlockApply_v1` (norm.rmsnorm)
  - `width`: pinned at 8
- `RmsNormScale_v1` (norm.rmsnorm)
  - `width`: pinned at 16
  - `routine`: pinned at 'cuda_vector'
  - `block`: pinned at 2
  - `warps`: pinned at None
  - `residual`: pinned at None
- `RmsNorm_v1` (norm.rmsnorm)
  - `width`
  - `routine`
  - `block`
  - `warps`
  - `residual`
- `PointwiseWhole_v1` (pointwise)
  - `operation`
  - `format`
  - `operand`
  - `output`
- `PointwiseElement_v1` (pointwise)
  - `operation`: pinned at 'add', 'divide', 'multiply', 'square'
  - `format`: pinned at 'bf16', 'f32'
  - `operand`: pinned at 'bf16_scalar', 'f32_scalar', 'vector', ('constant',1.0), ('constant',1e-06), ('constant',30.0), None
  - `output`: pinned at 'bf16', 'f32'
- `PointwiseRow_v1` (pointwise)
  - `operation`: pinned at 'add', 'divide', 'multiply'
  - `format`: pinned at 'bf16', 'f32'
  - `operand`: pinned at 'bf16_scalar', 'f32_scalar'
  - `output`: pinned at 'bf16', 'f32'
- `Pointwise_v1` (pointwise)
  - `width`: pinned at 4, 8
  - `operation`: pinned at 'add', 'divide', 'multiply', 'square'
  - `format`: pinned at 'bf16', 'f32'
  - `operand`: pinned at 'bf16_scalar', 'f32_scalar', 'vector', ('constant',1.0), ('constant',1e-06), ('constant',30.0), None
  - `output`: pinned at 'bf16', 'f32'
- `RotaryEmbeddingElement_v1` (position.rope)
  - `half`: pinned at 'first', 'second'
- `RotaryEmbeddingHead_v1` (position.rope)
  - `width`: pinned at 4, 8
  - `pairing`: pinned at 'halves', 'interleaved'
  - `routine`: pinned at 'inductor', 'vllm'
  - `norm`: pinned at None
- `RotaryEmbedding_v1` (position.rope)
  - `heads`: pinned at 1, 2
  - `width`: pinned at 4, 8
  - `pairing`: pinned at 'halves', 'interleaved'
  - `routine`: pinned at 'inductor', 'vllm'
  - `norm`: pinned at None
- `QuantizeGroup_v1` (quant.quantize)
  - `group_size`: pinned at 32
  - `scaling`: pinned at 'power_of_two'
  - `routine`: pinned at 'per_group'
- `QuantizeGroup_v1` (quant.quantize)
  - `group_size`: pinned at 32
  - `scaling`: pinned at 'power_of_two'
  - `routine`: pinned at 'per_group'
- `Quantize_v1` (quant.quantize)
  - `width`: pinned at 128, 16, 256, 32, 4
  - `group_size`: pinned at 128, 16, 256, 32, 4
  - `format`: pinned at 'e2m1', 'e4m3', 'int8'
  - `scaling`: pinned at 'absmax', 'given', 'power_of_two'
  - `routine`: pinned at 'flashinfer', 'int8_exact', 'nvfp4', 'per_group', 'per_token', 'static_cuda', 'static_div_full', 'triton'
  - `scale_format`: pinned at 'f32', 'ue8m0'
- `Dequantize_v1` (quant.quantize)
  - `width`: pinned at 4
  - `group_size`: pinned at 4
  - `format`: pinned at 'e4m3'
- `ReferenceDot_v1` (reference)
  - `depth`
- `ReferenceLinear_v1` (reference)
  - `depth`
  - `width`
  - `format`
  - `bias`
- `ReferencePointwiseElement_v1` (reference)
  - `operation`
- `ReferencePointwise_v1` (reference)
  - `width`
  - `format`
  - `operation`
- `ReferenceRmsNorm_v1` (reference)
  - `width`
  - `format`
- `ReferenceLayerNorm_v1` (reference)
  - `width`
  - `format`
- `ReferenceSoftmax_v1` (reference)
  - `width`
  - `format`
- `ReferenceRotaryEmbeddingHead_v1` (reference)
  - `width`
  - `format`
- `ReferenceRotaryEmbedding_v1` (reference)
  - `heads`
  - `width`
  - `format`
- `ReferenceAttentionHead_v1` (reference)
  - `keys`
  - `width`
  - `format`
  - `scale`
- `ReferenceAttention_v1` (reference)
  - `keys`
  - `heads`
  - `kv_heads`
  - `width`
  - `format`
  - `scale`
- `ReferenceEmbedding_v1` (reference)
  - `rows`
  - `width`
  - `format`
- `ReferenceArgmax_v1` (reference)
  - `width`
  - `format`
- `ArgmaxIndexGroup_v1` (sample.argmax)
  - `size`: pinned at 1, 2, 3, 4, 50, 64, 8
  - `level`: pinned at 0, 1, 2
  - `format`: pinned at 'bf16', 'f32'
  - `nan`: pinned at 'selected', 'skipped', None
  - `first`: pinned at False, True
  - `final`: pinned at False, True
- `ArgmaxIndexElement_v1` (sample.argmax)
  - `format`: pinned at 'bf16', 'f32'
- `ArgmaxIndex_v1` (sample.argmax)
  - `width`: pinned at 1, 130, 16, 2, 200, 50, 64
  - `format`: pinned at 'bf16', 'f32'
  - `nan`: pinned at 'selected', 'skipped'
  - `reduction`: pinned at 'scan', 'tree'
- `SpeculativeAcceptRow_v1` (sample.speculative)
  - `draft_count`: pinned at 1, 3
- `SpeculativeAccept_v1` (sample.speculative)
  - `draft_count`: pinned at 1, 3
  - `mode`: pinned at 'greedy', 'rejection'
  - `width`: pinned at 200, None
- `SpeculativeRecoveredTokenGroup_v1` (sample.speculative)
  - `size`: pinned at 8
- `SpeculativeRecoveredToken_v1` (sample.speculative)
  - `width`
- `GatherSwitch_v1` (select.gather)
  - `width`: pinned at 1, 2, 3, 4, 576
  - `word_bits`: pinned at 16, 32, 8
  - `swap`: pinned at False, True
- `GatherRows_v1` (select.gather)
  - `rows`: pinned at 16, 2, 20, 3, 4, 5, 6, 7, 9
  - `size`: pinned at 16, 2, 20, 3, 4, 5, 6, 7, 9
  - `k`: pinned at 1, 16, 2, 3, 4, 5, 8
  - `width`: pinned at 1, 2, 3, 4
  - `word_bits`: pinned at 16, 32, 8
  - `network`: pinned at 'butterfly', 'waksman'
- `GatherTags_v1` (select.gather)
  - `size`: pinned at 20, 33, 9
  - `k`: pinned at 16, 8
- `GatherRoute_v1` (select.gather)
  - `stage`: pinned at 0, 1, 2, 3, 4, 5
  - `rank_bits`: pinned at 3, 4
  - `swap`: pinned at False, True
- `GatherSettings_v1` (select.gather)
  - `size`: pinned at 20, 33, 9
  - `k`: pinned at 16, 8
- `TopKKey_v1` (select.topk): no statics
- `TopKRadixPass_v1` (select.topk)
  - `keys`: pinned at 20
  - `k`: pinned at 16
- `TopKRadixTies_v1` (select.topk)
  - `keys`: pinned at 20
  - `k`: pinned at 16
- `TopKRowValid_v1` (select.topk)
  - `keys`: pinned at 20
- `TopKShortRow_v1` (select.topk)
  - `k`: pinned at 16
- `TopKOneHot_v1` (select.topk)
  - `keys`: pinned at 20
- `TopKVerdict_v1` (select.topk)
  - `keys`: pinned at 20
  - `k`: pinned at 16
- `TopKAscending_v1` (select.topk)
  - `k`: pinned at 16
- `TopK_v1` (select.topk)
  - `keys`: pinned at 16, 20
  - `k`: pinned at 16
  - `output`: pinned at 'check', 'mask', 'row', 'short_row'
  - `counted`: pinned at False, True
