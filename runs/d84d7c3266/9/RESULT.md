# Job 9 at d84d7c326680: every phase passed; the replay aligns 667 of 667 launches

- **Ran:** `d84d7c326680`, unpatched, `PHASES="record close replay"`, `WORKLOADS=1x8x2`, one B300 card. r20261219-151942-479f, 6 min 59 s.
- **Passed:** `record`, `close`, `replay`: step 0 aligns 335 of 335 launches and step 1 332 of 332, `first_divergence` null, both steps' tokens equal.
- **Next:** job 11 (1x200x2) is submitted as r20261219-170158-0894; job 10 (4x64x16) is still running.

`replay/` and `record/store/` are here whole, with every log.
