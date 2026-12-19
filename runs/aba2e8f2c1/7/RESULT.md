# Job 7 at aba2e8f2c165: record and close pass; replay aligns 230 of 335 launches, then stops at a KV slot of 4294967295

- **Ran:** `aba2e8f2c165`, unpatched, `PHASES="record close replay"`, `WORKLOADS=1x8x2`, one B300 card. r20261219-121542-1dfb, 7 min 15 s.
- **Passed:** `record`, `close`; both replayed steps' tokens equal the record's (`steps_tokens_equal: 2`).
- **Stopped at:** `replay`: `launch-diverged: 1x8x2@1/256: step 0 rank 0 launch 230: call 0 port kv: slot 4294967295 outside kv_cache of shape (8192, 1, 64, 576)`; step 1 stops at launch 227 with the same message. 230 of 335 and 227 of 332 planned launches aligned (job 6: 2 of 336).

`replay/` (with `launches/`, `replay.json`) and `record/store/` are here whole, with every log. Job 8 (4x64x16) is still running.
