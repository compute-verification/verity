# Replay alignment, fifth round (branch ideal/align-5, from eacddadf190): the dense prefill (run-11, 1x200x2)

Status: done. Step 0: 11/336 before; after, 28/339 on the stream alone (it stops at the first read the card never
made, launch 28's slot mapping) and 339/339 with those reads filled in (below). Step 1 332/332 throughout. Every fix
is a rule read from the pinned vLLM source; no tolerance. Commits 1659e69c9e8, a0f0524b547 (not pushed).

## How alignment is run here
Scratch copy in /tmp/claude-0/s/912047678080/scratchpad/a5 (run-11's store and 0.jsonl; env.sh; tools/run.py is
round four's runner, EMU=1 fills reads the stream lacks). The record was served at d84d7c326680, whose engine
settings were max_model_len 16384, num_gpu_blocks_override 8192; this branch's supported.toml now says 1048576/16386
(f0d07556d8a), so `benchmark.py align` refuses `setting-mismatch` at once. The runner loads the configuration with
the served engine values (scratch only). Nothing those two settings change is reached by a 200-token prompt.

## Baseline (eacddadf190), reproduced
step 0 11/336 `launch 11: constants {'head_size': 64, 'is_neox': False} where the plan names {}`, step 1 332/332.

## Divergences, in order
1. launch 11 `_C.rotary_embedding` (the dense prefill's query rope, models/deepseek_v32/attention.py:498, rotary_emb
   from get_rope(qk_rope_head_dim, is_neox_style=False) at :264-269; rotary_embedding/base.py forward_cuda passes
   self.head_size and self.is_neox_style). Rule: kernels/attention.py `rotary(head_size, neox, writes)`, the one
   signature of the op, its constants head_size and is_neox; used by the dense prefill (rope dim, False) and by the
   GQA `Rotary` (head_dim, True). Then `query` is not row_major: the kernel reads query at its token and head
   strides (csrc/libtorch_stable/pos_encoding_kernels.cu:156-165, query.stride(0), query.stride(-2)); query is the
   rope columns of q. Rule: its x and out ports are STRIDED (both kernels). -> 13.
2. launch 13 kv_b's quant reads the latent's first 512 columns of the norm-rope kernel's joined `latent` output
   (kv_out_ptr then kpe_out_ptr); alignment refused any column cut of a joined port. Rule: replay/align.py
   `_joined_columns`: a cut of a joined row is read from the parts that hold it, a run cut where one part ends.
   -> 15.
3. launch 15 `trtllm_ragged_attention_deepseek` constants (v1/attention/backends/mla/prefill/trtllm_ragged.py:119-138
   run_prefill_new_tokens: batch_size the prefills, max_q_len = max_kv_len the longest, bmm1_scale the softmax scale,
   bmm2/o_sf 1.0, causal, no pdl, return_lse False for this call, window -1) plus what vLLM leaves to FlashInfer's
   defaults, which the stream shows: backend 'trtllm-gen', num_elts_per_sage_attn_blk 0,0,0,0. Rule:
   `ragged_constants`. Then q_nope reads `tensors.0` of the cat, the nope columns of q at its strides: STRIDED.
4. launch 15 k_rope reads the key at head 0; vLLM fills the key by two copies (k[..., :192] = k_nope,
   k[..., 192:] = k_pe broadcast over heads, source strides (64, 0, 1)), so the read is a part of a copy other than
   whole rows. Rule: replay/align.py `_copied_box` (was `_copied_rows`): a box of a copy's destination (each of its
   dimensions one of the destination's, at its stride, from some index) is the same box of its source.
   -> 28 on the stream alone: launch 28 (layer 1's norm-rope) reads slot_mapping_ptr, which the card never read
   (its replay stopped at 11). From here the reads the stream lacks are filled (below). -> 199.
5. launch 199, the draft layer's first pass: vLLM ran the indexer (cp_gather_indexer_k_quant_cache, mqa logits,
   top_k_per_row_prefill) before its dense attention; the plan skipped it as on the model's layers. Cause:
   models/deepseek_v32/attention.py:220-230: the indexer's short-prefill skip (`_dense_mha_metadata_layer_name`) is
   enabled only `not is_mtp_layer` (and not skip_topk); layers/sparse_attn_indexer.py:409-421. Rule:
   `SparseMlaIndexer` skips a dense prefill's indexer except on the draft layer. Plan 336 -> 339. -> 339/339.

## Reads filled in (scratch, EMU=1)
Through launch 199: slot_mapping_ptr of layers 1-6 and the draft (the same tensor, allocation 93, whose real read at
launch 4 is slots 64..263; filled with exactly those), the draft indexer's block_table and cu_seq_lens (blocks 1..4,
[0, 200], consistent with those slots), aten.index's row (199) and the first draft pass's ids (the step's sampled
token 136059, the stream's real read at 182). Draft passes 2-5 (launches 220-339) as in rounds three and four: each
pass's argmax return, the next pass's ids, its slot mapping and sparse block tables, emulated consistently (the
argmax value is made up, so they test the wiring, not the value).

## What needs the card
Nothing the stream holds disagrees. One-card job: replay at a0f0524b547, PHASES="replay", reusing run-11's record and
close (WORKLOADS=1x200x2, glm53-7l-fp8-b300-tp1-mtp5); note the branch's supported.toml no longer matches run-11's
engine settings (max_model_len, num_gpu_blocks_override), so the record must be redone at this head or the replay
refuses setting-mismatch before any launch. Return replay/launches/0.jsonl and replay.json.

## Program and advice
The draft layer's dense prefill (a prompt past a decode's rows, at most top-k keys) now plans the indexer's gather,
logits and top-k launches: three launches and their calls more per such step (339 for run-11's step 0). Nothing
else in a Program changes: the rotary and ragged signatures' constants and the views are alignment's, not the
circuit's. The pinned GLM step counts (test_kernels, test_glm_step's advice pin) pass unmodified: they plan short
prompts.

## Tests
- test_glm_step `test_a_dense_prefill_states_vllms_constants_and_runs_the_indexer_on_the_draft_layer_alone`
  (rules 1, 3, 5; 0.4 s).
- test_align `test_columns_of_a_joined_row_are_read_from_the_arguments_that_hold_them` (rule 2) and
  `test_a_box_of_a_copy_is_the_same_box_of_its_source` (rule 4; replaces the rows-only test, whose (1, 3) cut is a
  box and now reads its source); the part-of-a-copy refusal now reads "other than a box of it".

## Gates (a0f0524b547)
pytest (not slow) tests/adapters/vllm tests/benchmarks/serving: 688 passed. ruff on the four files touched: all
checks passed. Nothing under benchmarks/ changed. Trailer: system attribution (Claude Opus 5.5), as in rounds three
and four.
