# Job 15 at 695aff88c0c1: ok; every phase passed, and each replay aligns every launch

- **Ran:** `695aff88c0c1`, unpatched, your command unchanged but `WORK=/tmp/ideal-work` (`WORKLOADS=1x8x2,4x64x64,4x64x64`, one B300 card, nothing beside it on the node). r20261219-214551-6c94, 52 min 34 s.
- **Passed:** `summary.json` says `ok: true`; `build`, `ties`, `checkpoint`, `plain`, `record`, `close`, `replay` and `figures` all pass. `result.json`: `aligned_launches_ratio` 1.0 in all three trials; `recording_throughput_ratio` 0.706 for `1x8x2` and 0.809 and 0.783 for the two `4x64x64` (plain 106.2 and 109.3 tokens/s, recording 85.9 and 85.6); `prechecked_calls_ratio` 0.666 and 0.828.
- **Phase seconds:** build 65, ties 39, checkpoint 55, plain 452, record 172, close 529, replay 1,815 (380, 691, 705), figures 0.2. `out/figures/` is empty.

`out/` (summary.json, result.json, node.txt, plain, record with its store, close, replay with its launch streams) and the logs are here whole.
