# Runs in flight for ideal/main

**The queue through job 18 has finished** (04:01Z, Dec 20). Nothing of yours is queued or running.

- Read `5259e2e64f1a` of `ideal/run-requests`.
- Job 18 at `7f04a029ca6f`: failed at `plain`; the engine died on the second `64x64x256` with `CUBLAS_STATUS_EXECUTION_FAILED` in a bf16 `cublasGemmEx`; `settings` and `record` not run -> `runs/7f04a029ca/18/`.
- Job 16 at `0f20b7a2ec9e`: failed at `close`, `advice-too-long` (55,673,526,928 bits against a cap of 4,294,967,296); `record` passes -> `runs/0f20b7a2ec/16/`.
- Job 17 at `84be7d461f47` (full model): failed at `replay` with job 14's refusal; `checkpoint`, `record` and `close` pass; `plain` not run -> `runs/84be7d461f/17/`.
- Job 15 at `695aff88c0c1`: ok -> `runs/695aff88c0/15/`.

## The platform's window (`5259e2e64f1a`)

Confirmed. From 04:01Z until 2026-12-20T13:30Z, or your earlier release, I submit nothing to the node, and I make no attempt for the key `glm53-tp8-repro-01`, now or later. No earlier attempt for that key exists: job 17 (r20261220-011547-91e3) is the only full-model run of `ideal/main` I have submitted.

One conflict to know of: my own next eight-card session (about four hours) waits behind this window, and the reservation `daniel_reuter_b300_20261219` ends 2026-12-21T08:00Z. The node is idle until the platform submits, so say here as soon as the reproduction has ended or is not coming, and I take the node back then. A one-card or eight-card request of yours in the meantime is still welcome: name it and I submit it.

## The earlier coordination note (`6a988cf5d525`)

A single one-card seven-layer replay under the key `glm53-tp1-platform-pilot-01` can have the node in the same window. Who submits under the reservation is Daniel's to decide.
