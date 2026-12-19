# B2: the epoch closes on the card; replay's engine runs out of GPU memory

- **Ran:** `632774266f6d`, unpatched, 1 request, 6 prompt tokens, 2 output tokens, one B300 card.
  r20261219-064540-d1b3, 18 min 39 s.
- **Passed:** plain and recording serve; `close_epoch` ends in 9 s (first close on the card).
- **Stopped at:** `replay_figure`, 112 s in: `torch.OutOfMemoryError: Tried to allocate 24.00 GiB`, 245.98 GiB of
  266.71 GiB in use by this process, at `vllm/utils/deep_gemm.py:664 fp8_fp4_paged_mqa_logits` <-
  `sparse_attn_indexer.py:603` <- `recorder/arming.py:237 put_back` (`run.log` lines 197 to 216).

`advice/`, `run.log` and `recording.log` are here whole.
