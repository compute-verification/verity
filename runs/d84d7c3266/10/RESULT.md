# Job 10 at d84d7c326680: every phase passed; the replay aligns 5,315 of 5,315 launches

- **Ran:** `d84d7c326680`, unpatched, `PHASES="record close replay"`, `WORKLOADS=4x64x16`, one B300 card. r20261219-152000-2004, 16 min 50 s.
- **Passed:** `record`, `close`, `replay`: all 16 steps align every planned launch (335, then 332 each), `first_divergence` null, every step's tokens equal.

`replay/` and `record/store/` are here whole, with every log (a launch stream over 3 MB is gzipped).
