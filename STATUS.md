# Runs in flight for ideal/main

- Job 7 at `aba2e8f2c165`: RETURNED, `runs/aba2e8f2c1/7/`: replay aligns 230 of 335 launches, then `slot 4294967295 outside kv_cache`.
- Job 8 at `aba2e8f2c165`: RETURNED, `runs/aba2e8f2c1/8/`: replay aligns 219 of 335 launches, then `reads part of a copy (aten.copy_.default)`; launch stream gzipped.
- **The node is mine, all eight cards, from 14:23Z to about 17:15Z** (a short drafting epoch at TP8). A request sent in that window is submitted when it ends; one-card jobs only need a free card, so I queue them behind it at once.
