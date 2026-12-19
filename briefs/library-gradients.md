# Gradients lane report (branch ideal/lib-gradients, working copy cut/wt/i-recorder; not pushed)

Commits on top of ideal/lib-base-2: ea033e34ddb (merge of the five training branches), 4a38e23314e (layers head
ae1df167404), 462ce47b1d3 (naming rule, `contraction`, `aggregation`, `splits`, WarpReduceF32, fmaxf moved),
30255c51257 (attention head b7632f6), 29388bb39ce (one softmax; `operations/training/` deleted), c92a8604475
(vocabulary), then WarpReduceF32 pins and flash's public `transpose_tile`.

## Files by area
- activation: gated_backward.py
- attention: flash.py (adds FlashAttentionHead_v1 and parts), flash_backward.py, eager.py, eager_backward.py
- embedding: embedding_backward.py (top level, beside embedding.py)
- linear: matmul_backward.py (launch rule only; two bindings in matmul's sidecar)
- loss (new area): cross_entropy.py, cross_entropy_backward.py, log_softmax.py, negative_log_likelihood.py,
  negative_log_likelihood_backward.py
- norm: layer.py, rmsnorm.py (routine "aten" folded in), rmsnorm_backward.py
- optimizer (new area): adamw.py, sgd.py, gradient_clip.py
- position: rope.py (routine "aten" folded in), rope_backward.py
- top level: softmax.py, softmax_backward.py (new: the one softmax)
- math/float.py: WarpReduceF32_v1{operation}, fmaxf, nan_bit, zero_merged_key, unsigned_less (from moe/router.py)
Each has its `_reference.py`, sidecar, pins where pinned, and test under tests/library/circuits/.

## Renames (old -> new)
- TokenEmbeddingGradient* -> TokenEmbeddingBackward* (all parts)
- CrossEntropyRowBackward/TileBackward/ElementBackward/Targets -> CrossEntropyBackwardRow/Tile/Element/Targets
- NllLoss -> NegativeLogLikelihood, NllLossBackward -> NegativeLogLikelihoodBackward; static reduction -> aggregation
- RmsNormWeightGradient{rows,blocks} -> RmsNormBackwardWeight{rows,splits}
- SiluBackward/Output/Reduction{math} -> GatedActivationBackward/Output/Reduction{contraction} (static math -> contraction)
- RmsNormForward -> RmsNorm{routine="aten"}; RotaryEmbeddingForward -> RotaryEmbeddingHead{routine="aten"}
  (+RotaryEmbeddingHeadBf16); RotaryEmbeddingBackward -> RotaryEmbeddingHeadBackward (layers head)
- CausalAttention* -> FlashAttentionHead* / EagerAttention* (attention head)
- SoftmaxWarp (eager) -> softmax.SoftmaxWarp, reached as Softmax_v1{width<=2048}; SoftmaxWarpBackward -> SoftmaxBackward
- op_circuits WarpReduceMax/WarpReduceSum -> WarpReduceF32{operation=max/add}
- flash._transpose -> flash.transpose_tile (private helper imported across files)

## Folds and their checks
- RmsNorm "aten": RmsNorm_v1{width=128,routine='aten',block=32} and=528723, type 6d84eddb = old RmsNormForward. Same.
- Rope "aten": RotaryEmbeddingHead{width=8,...,'aten'} pin = old RotaryEmbeddingForward{width=8}. Same.
- Softmax: stochastic's block kernel moved into softmax.py; its pins (SoftmaxStep, SoftmaxElement, SoftmaxLane x3)
  moved with it and check ok. SoftmaxWarp_v1{width=6} and=99060 type 4659cae0 = the attention head's. Same.
  EagerAttentionSoftmaxRow{keys=6,width=64} 105307 = old. SoftmaxBackward{width=6} pin = old SoftmaxWarpBackward. Same.
- WarpReduceF32{add} 24211 / 509d5734 = WarpReduceSum_v1; {max} 5735 / 2b3895e8 = WarpReduceMax_v1. Same (now pinned).
- SoftmaxStep{max} with math.float fmaxf = SoftmaxF32MaxStep_v1 pin (test_softmax). Same.
- Not merged: WarpReduceSum vs RmsNormWarp{lanes=32,xor}: different (24211 vs 25172); kept apart.
- FlashAttentionHead_v1 vs FlashAttention_v1: two operations (q is a causal sequence of a head with lse, versus one
  decode row a head); kept apart.

## Pins
`circuit-check --update-pins` on all 24 touched sidecars, one at a time: 0 failures, 242 pins ok, none changed. Every
serving pin (flash, rope, rmsnorm, matmul, float, router, stochastic) unchanged; the only json change is the two new
WarpReduceF32 pins. Every renamed key carries the old key's and/type (pin map checked against ea033e34ddb, b7632f6,
ae1df167404). Lowered against the old lowerings, unpinned: LayerNorm{width=4} 110544, RmsNormBackward{width=128,block=32}
1011934, RmsNormBackwardWeight{rows=64,splits=1} 108901: same.
Not compared: FlashAttentionHead* and EagerAttention_v1/EagerAttentionBackward_v1 (the attention head changed their
bindings; the old CausalAttention_v1 bindings ran out of memory under 6.5 GB); FlashAttentionBackward_v1 parts
(only the attention head's own record). 59 composite bindings have no pin (listed in circuit-check's reports).

## Vocabulary (briefs/vocabulary.md, section "Gradients")
contraction ("fma"|"mul_add", was math; AdamW already used it); aggregation ("mean"|"sum", was reduction); splits (was
blocks); routine "aten"; WarpReduceF32 operation; epsilon an input port in LayerNorm and RmsNorm "aten", by design.
Left: AllReduce/ArgmaxIndex `reduction` (serving); launch keywords keep aten's `reduction` int; Matmul's `step` uses
"fma"/"mul_add" for the choice `contraction` names.

## Remaining op_circuits imports (these files)
- gated_backward: torch_train (TT), boolean_moe.nv_expf_in; reference: numerics.torch_kernels
- eager: cublas_bf16, torch_train.Transpose
- embedding_backward: dsa I32Sub/U32And, flashmla U32Ge, torch_attention transpose(s); reference: derived_rows
- matmul_backward: cublas_bf16
- log_softmax: ref_prims; references of log_softmax, cross_entropy(+backward), nll(+backward): numerics.torch_kernels
- layer: prims, b1 (ZERO32, f32c); reference: torch_kernels
- rmsnorm (aten parts): torch_train; rmsnorm_backward: torch_train; references: torch_kernels
- adamw, sgd, gradient_clip: host_f64
- rope (aten part): torch_attention.rope_hf; rope_backward: torch_attention.rope_hf_backward
- softmax: boolean_moe nv_expf_in/out, torch_attention.nv_expf; softmax_reference: torch_kernels, derived_rows
- flash.py (head parts) and flash_reference: as on the serving side (boolean_attention, prims, moe NvExpf, ...)

## Tracer's to-do (adapters/torch, read only)
Today the training rules emit op_circuits Definitions (CPU reference forms, Fa2Train*, EmbeddingGradF32, NvExpf,
cublas train_route). To call the new ones, each rule calls the file's `launch` and binds what it returns:
- SiluBackward -> gated_backward.launch(width=, activation=, routine=, contraction=) -> statics of GatedActivationBackward
- aten.native_layer_norm -> norm/layer.launch(shapes, dtypes) -> LayerNorm statics (epsilon is a port)
- aten RMS norm (forward) -> rmsnorm.launch(routine="aten", ...); backward -> rmsnorm_backward.launch(rows=, width=,
  multiprocessors=, threads=) -> (RmsNormBackward, RmsNormBackwardWeight) statics
- rope -> rope.launch(routine="aten", ...); rope_backward has no launch yet
- EmbeddingDenseBackward -> embedding_backward.launch(operation, gradient_shape, token_count, rows, dtype, ...) ->
  (Definition name, statics)
- LogSoftmax / LogSoftmaxBackward / NllLossForward / NllLossBackward -> log_softmax.launch (CPU), cross_entropy.launch
  and cross_entropy_backward.launch (CUDA, return a bound Definition), negative_log_likelihood(_backward).launch
  (device=, reduction= aten's int, weighted=, ignore_index=) -> bound Definition
- SoftmaxBackward / SafeSoftmax -> softmax / softmax_backward: no launch yet (bind Softmax{width}, SoftmaxBackward{width})
- SDPA forward/backward -> flash.launch (FlashAttentionHead route) and flash_backward.launch(shape, dtype, causal=,
  dropout=, scale=, sms=, deterministic=); eager / eager_backward have no launch
- Matmul -> matmul_backward.launch(shapes, dtypes, layouts, cc) -> (role, Matmul row statics)
- FusedAdamW / ForeachAdd (SGD) / FullReduce (clip) -> adamw.launch, sgd.launch, gradient_clip.launch(widths, dtype=,
  ...) -> list of (Definition, statics)
The launch return shapes differ (dict, tuple, bound Definition, list); one return shape would make the rule uniform.
