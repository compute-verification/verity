# Full context: report

Branch `ideal/full-context` at faaa8be0aad (on d84d7c32668), in /tmp/claude-0/s/912047678080/scratchpad/cut/wt/i-align.
Not pushed. Gate: 687 passed (tests/adapters/vllm, tests/benchmarks/serving, tests/test_vllm_boundary.py, not slow),
ruff clean. Touched only adapters/vllm/** and tests/adapters/vllm/**. Trailer: the session's attribution reminder
(Opus 5.5 + Claude-Session), not the lane's "Fable 5.2" line.

## 1. Maximum context and what vLLM allocates (vllm-src d9105ea)
- GLM-5.3 max context: config.json `max_position_embeddings` = 1,048,576, rope default, no scaling (checkpoint
  aca966e, the digest supported.toml pins). The two 7-layer configurations inherit it (sizes replace no length).
- Warm-up (v1/worker/gpu/warmup.py, run unconditionally under the V2 runner, gpu_worker.py:795): prompt_len = q+1
  (:246), decode_len = prompt_len + 5q (:254), num_reqs = min(max_num_seqs, B // max(q+1, q)) (:282), and also
  <= (num_blocks-1) // blocks_per_req (:290). q = 6, B = 16384, S = 1024: 1024 requests, 6144 rows. Pool doesn't bind
  (decode_len 37 fits one block; 16385 // 1 >= 1024).
- Decode logits (utils/deep_gemm.py:650 docstring; sparse_attn_indexer.py:603): f32 [B*next_n, max_model_len], at
  warm-up AND at every served decode step. R = q*min(S, B//q) = 6144 rows -> 4*6144*2^20 = 24.00 GiB per card (TP does
  not shrink it). Profile reserves only 512 MiB (sparse_attn_indexer.py:340). No vLLM setting sizes the warm-up except
  max_num_seqs/max_num_batched_tokens themselves (and the pool cap); no skip flag. Kept S=1024 and budgeted the 24 GiB.
- Indexer prefill key workspace: 40*L tokens * 132 B (v1/attention/backends/mla/indexer.py:642-652;
  sparse_attn_indexer.py:254-272, 328-336) = 5.16 GiB at L = 2^20. Profiled.
- Prefill logits: <= 512 MiB per launch; vLLM splits chunks so M*N <= 2^27 words (indexer.py:180-226, :1095).
- top-k buffers: B * 2048 int32 = 128 MiB, one for the target (deepseek_v32/nvidia/model.py:185), one for MTP
  (nvidia/mtp.py:75).
- KV cache per token per rank (MLA latent replicated across TP): MLA fp8 576 B a layer (kv_lora 512 + rope 64 at fp8;
  layer/attention/mla_attention.py:1272), indexer 128 + 128/128*4 = 132 B on layers with their own indexer
  (deepseek_v2.py:720; deepseek_v32/attention.py:162-185). Full model: 79*576 + 22*132 = 48,408 B/token. 7-layer:
  8*576 + 5*132 = 5,268 B/token, which matches the recording's measured 207.98 GiB / 42,390,720 tokens exactly.
- Override: num_gpu_blocks_override replaces the profiled pool outright (v1/core/kv_cache_utils.py:1073, :2598-2615);
  one block is the null block.
- Block tables: max_num_reqs x cdiv(L,64) int32 = 64 MiB per group; all_token_ids [max_num_reqs, L] int32 is pinned
  host memory via UVA (v1/worker/gpu/states.py:34-38): 4 GiB host per rank (32 GiB host on tp8). Not on the card.
- CUDA-graph pool, activations, CUDA context: measured by vLLM, not computable here (13.05 GiB graphs on the 7l record).
- A prompt longer than max_model_len: vLLM refuses by name (v1/engine/input_processor.py:469). Output ends at
  max_model_len with finish "length", which the record holds. No adapter-side cap anywhere.

## 2. What changed
- supported.toml: max_model_len = 1048576, num_gpu_blocks_override = 16386 for every entry (base, inherited by `like`).
  Pool rule (test_configuration): blocks = ceil((max_model_len + drafted)/block_size) + 1 (null block)
  = ceil(1048581/64)+1 = 16386 = 1,048,704 tokens. Per card: full model tp8 47.28 GiB; 7l tp1 and tp8 5.15 GiB.
  Same number for recording and replay (stated, not profiled).
- Memory rule (replay/engine.py `allocations`, `fit`; called in `arguments`, the one door to both engines' arguments):
  weights (rank's regions, FP8 scales at f32 blocks) + KV pool + 4*decode_logits + 512 MiB prefill logits +
  40*L*132 + top-k buffers <= card.memory (calibration/hardware/cards/b300-sxm-270gb.toml store.dram, 270 GiB, now
  read as `Card.memory`). Refusal `memory-exceeded` names each figure and the card's bytes. Totals per card:
  full tp8: weights 89.91 + KV 47.28 + decode logits 24.00 + 0.50 + 5.16 + 0.25 = 167.09 GiB, 102.9 GiB left for what
  vLLM measures; 7l tp1: 44.94 GiB (225 left); 7l tp8: 41.84 GiB (228 left).
- kernels/attention.py: `decode_logits` kept (doc corrected: profile reserves none of it); `kv_bytes`,
  `indexer_key_bytes`, `GATHERED`, `prefill_chunks` (vLLM's split_indexer_prefill_chunks); the 512 MiB comparison of
  decode logits is gone (its test replaced).
- errors.py: new reason `memory-exceeded`.
- Advice header changes (engine.max_model_len, num_gpu_blocks_override): a record made before is refused
  setting-mismatch at close/replay. Re-record.

## 3. Short-context assumptions at full context
- Indexer prefill plan (kernels/attention.py SparseMlaIndexer): planned one gather + one logits + one top-k launch;
  its check was sum(keys) > 2^27, while vLLM splits whenever rows*keys > 2^27. Between the two (e.g. a fresh
  12,000-token prompt) the plan silently disagreed with vLLM's launches. FIXED to refuse `kernel-missing` naming the
  launch count whenever vLLM splits. Consequence: the largest fresh prompt the plan takes in one step is 11,585
  tokens (11585^2 <= 2^27); any prefill chunk deep into a long context (e.g. 16,384 tokens at position 1,032,192:
  128 launches) refuses. Planning vLLM's multi-chunk prefill (per chunk: a gather only on its first sub-chunk,
  chunk-local key offsets, per-chunk top-k numRows) is the open work; not done blind without a card.
- Dense prefill up to top-k (2,048) keys, sparse beyond (attention_split): independent of L. Fine.
- Decode selector `max_seq_len` and paged logits `max_model_len` constants, to_slots `bt_stride0` = cdiv(L,64)
  aligned = 16,384, sampling.py's max_model_len: all constants read from the configuration; tests updated to 2^20 / 16,384.
- Circuit precheck (compiler/circuit.py `_precheck`, K_MAX = 18): an indexer logits row over N keys has N*1024 input
  bits, past 2^18 at N > 256; long rows are refused `size` already at 16k. Not context-specific; not the adapter's to fix.
- Canonical top-k extension (serving_kernels/dsa_topk): stress-tested to 131,072 columns (benchmarks/dsa_topk/stress.py
  DECODE_WIDTH); decode logits are now 1,048,576 wide. Untested at that width: the card jobs below exercise it.
- Advice widths: no field scales with max_model_len (positions and lengths are records, not fixed-width).

## 5. Card jobs, smallest first
1. Engine build and tiny record/close/replay at full max_model_len, one B300:
   CONFIGURATION=glm53-7l-fp8-b300-tp1-mtp5 PHASES="checkpoint record close replay" WORKLOADS=1x8x2
   TIMEOUTS=record=20,close=10,replay=25 (--gpus 1, ~60 min box). Expect "max model len 1048576", a KV cache of
   ~1,048,704 tokens on both engines, no CUDACachingAllocator warning; the warm-up's 24 GiB now has ~225 GiB beside it.
2. One long prompt, the longest the plan takes in one step: WORKLOADS=1x11584x8, same configuration, PHASES="record
   close replay". Measures prefill of 11.6k keys through record, compile and replay; tests the top-k at 1M-wide decode rows.
3. True full-context request (1x1048000x8): vLLM serves it (64 prefill chunks of 16,384; 128 indexer sub-launches
   per chunk at the end); close refuses kernel-missing at the first chunk past 11,585 keys until multi-chunk prefill
   is planned. Estimate on the full model tp8 (scaled, not measured): linear FLOPs ~2*40e9*1e6 = 8e16, indexer
   ~21 layers * (L^2/2) * 32 heads * 128 * 2 = 9.5e16 fp8: ~2e17 FLOPs, ~6 s at 8 x 4.5 PF dense peak, 20-60 s at
   10-30% MFU. Memory: measured only as stated allocations here (167 GiB of 270 per card); KV per full request
   47.28 GiB per card. Eager replay at least several times the served time.
