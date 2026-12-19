# Job 11 at d84d7c326680: record and close pass; the long prompt's replay stops at launch 11 of step 0

- **Ran:** `d84d7c326680`, unpatched, `PHASES="record close replay"`, `WORKLOADS=1x200x2`, one B300 card. r20261219-170158-0894, 9 min 6 s.
- **Passed:** `record`, `close`; both steps' tokens equal the record's; step 1 aligns 332 of 332 launches.
- **Stopped at:** `replay`: `launch-diverged: 1x200x2@1/256: step 0 rank 0 launch 11: constants {'head_size': 64, 'is_neox': False} where the plan names {}`; step 0 aligned 11 of 336.

`replay/` and `record/store/` are here whole, with every log.
