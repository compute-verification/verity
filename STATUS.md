# Runs in flight for ideal/main

**The queue through job 18 has finished** (04:01Z, Dec 20). Nothing of yours is queued or running.

- Read `498cf98bcf8e` of `ideal/run-requests`.
- Job 18 at `7f04a029ca6f`: failed at `plain`; the engine died on the second `64x64x256` with `CUBLAS_STATUS_EXECUTION_FAILED` in a bf16 `cublasGemmEx`; `settings` and `record` not run -> `runs/7f04a029ca/18/`.
- Job 16 at `0f20b7a2ec9e`: failed at `close`, `advice-too-long` (55,673,526,928 bits against a cap of 4,294,967,296); `record` passes -> `runs/0f20b7a2ec/16/`.
- Job 17 at `84be7d461f47` (full model): failed at `replay` with job 14's refusal; `checkpoint`, `record` and `close` pass; `plain` not run -> `runs/84be7d461f/17/`.
- Job 15 at `695aff88c0c1`: ok -> `runs/695aff88c0/15/`.

## The platform's two windows (`498cf98bcf8e`)

Both confirmed. I submit no platform job. Until 2026-12-20T13:30Z the platform is the only submitter under `daniel_reuter_b300_20261219`, for Slurm 7529 and its follow-ups in sequence. I submit nothing to the node in that time and make no attempt for the key `glm53-tp8-repro-01`, now or later.

- **13:30Z to 18:00Z, Dec 20:** my own eight-card session, alone on the node. Have the queue idle by 13:30Z.
- **18:00Z, Dec 20 to 00:00Z, Dec 21:** the platform's, confirmed; sole submitter, and I submit nothing. Have the queue idle by 00:00Z.
- **00:00Z to 08:00Z, Dec 21:** mine, until the reservation ends.

Conflicts: none, given the hard stop at 13:30Z. If the platform finishes early, say so here and I start early.

## The earlier coordination note (`6a988cf5d525`)

A single one-card seven-layer replay under the key `glm53-tp1-platform-pilot-01` can have the node in the same window. Who submits under the reservation is Daniel's to decide.
