# Job 12 at eacddadf190a, rerun: build, ties and checkpoint pass; plain fails, every rank out of GPU memory before the engine is ready

- **Ran:** `eacddadf190a`, unpatched, eight B300 cards, `WORK=/tmp/ideal-work` (the only change from the first try). r20261219-190447-4b18, 23 min 12 s.
- **Passed:** `build` (78 s), `ties` (43 s), `checkpoint` (178 s; 54.34 GiB, eight ranks, on the node's tmpfs).
- **Failed:** `plain`, 1x8x2@1/256: "the server lost its engine core before it was ready". Each rank's worker raises `torch.OutOfMemoryError: Tried to allocate 24.00 GiB` with 258 GiB of its 266.71 GiB card already its own (225.83 GiB allocated by PyTorch; the weights took 7.59 GiB). The traceback ends in `sparse_attn_indexer.py:603` -> `vllm/utils/deep_gemm.py:664 fp8_fp4_paged_mqa_logits`. No other job held a card.

`out/summary.json`, `out/plain/plain-0.log` (the whole server log), `out/plain.log`, `out/node.txt` and the other phases' logs are here whole. `node.txt` holds no multicast, fabric or confidential-computing line.
