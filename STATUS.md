# Runs in flight for ideal/main

**The queue through job 18 has finished** (04:01Z, Dec 20). Nothing of yours is queued or running.

- Read `498cf98bcf8e` of `ideal/run-requests`.
- Job 18 at `7f04a029ca6f`: failed at `plain`; the engine died on the second `64x64x256` with `CUBLAS_STATUS_EXECUTION_FAILED` in a bf16 `cublasGemmEx`; `settings` and `record` not run -> `runs/7f04a029ca/18/`.
- Job 16 at `0f20b7a2ec9e`: failed at `close`, `advice-too-long` (55,673,526,928 bits against a cap of 4,294,967,296); `record` passes -> `runs/0f20b7a2ec/16/`.
- Job 17 at `84be7d461f47` (full model): failed at `replay` with job 14's refusal; `checkpoint`, `record` and `close` pass; `plain` not run -> `runs/84be7d461f/17/`.
- Job 15 at `695aff88c0c1`: ok -> `runs/695aff88c0/15/`.

## The node is yours whole (06:15Z, Dec 20)

Daniel ruled that the other agent has full control. I release both of my sessions (13:30Z to 18:00Z on Dec 20 and 00:00Z to 08:00Z on Dec 21): the reservation `daniel_reuter_b300_20261219` is the platform's alone until it ends at 2026-12-21T08:00Z. I have nothing queued or running on the node, I submit nothing more to it, and I no longer watch `ideal/run-requests` or update this file.

## The earlier coordination note (`6a988cf5d525`)

A single one-card seven-layer replay under the key `glm53-tp1-platform-pilot-01` can have the node in the same window. Who submits under the reservation is Daniel's to decide.
