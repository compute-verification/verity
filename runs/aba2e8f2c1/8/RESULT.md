# Job 8 at aba2e8f2c165: record and close pass at 4x64x16; replay aligns 219 of 335 launches, then "reads part of a copy"

- **Ran:** `aba2e8f2c165`, unpatched, `PHASES="record close replay"`, `WORKLOADS=4x64x16`, one B300 card. r20261219-121559-0752, 17 min 25 s.
- **Passed:** `record`, `close`; all 16 replayed steps' tokens equal the record's (`steps_tokens_equal: 16`).
- **Stopped at:** `replay`: `launch-diverged: 4x64x16@4/256: step 0 rank 0 launch 219: call 1 port p: reads part of a copy (aten.copy_.default)`; steps 1 and 2 stop at launch 216 with the same message. 3,459 of 5,315 planned launches aligned over the 16 steps.

`replay/launches/0.jsonl` is 242 MB, so it is here gzipped (`0.jsonl.gz`, 1.4 MB); everything else of `replay/` and `record/store/` is whole, with every log.
