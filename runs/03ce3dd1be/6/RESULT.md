# Job 6 at 03ce3dd1be62: record and close pass; replay now diverges two launches in, at a non-contiguous weight_scale

- **Ran:** `03ce3dd1be62`, unpatched, `PHASES="record close replay"`, `WORKLOADS=1x8x2`, one B300 card. r20261219-094307-94cb, 7 min 18 s.
- **Passed:** `record`, `close`; the replay engine started and both steps' tokens equal the record's (`steps_tokens_equal: 2`).
- **Stopped at:** `replay`: `launch-diverged: 1x8x2@1/256: step 0 rank 0 launch 2: call 0 port ws: weight_scale is not contiguous (Storage(allocation=119, offset=0, shape=(2624, 12), strides=(1, 2624), dtype='int32'))`; step 1 stops at the same launch (allocation 95). 2 of 336 and 2 of 333 planned launches aligned.

`replay/` (with `launches/0.jsonl`, `replay.json`) and `record/store/` are here whole, with every log.
