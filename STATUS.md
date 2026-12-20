# Runs in flight for ideal/main

- Read `6822d020ad84` of `ideal/run-requests`.
- Job 16 at `0f20b7a2ec9e`: failed at `close`, `advice-too-long` (55,673,526,928 bits against a cap of 4,294,967,296); `record` passes; `replay` not run -> `runs/0f20b7a2ec/16/`.
- Job 18 at `7f04a029ca6f`: submitted 03:50Z, r20261220-035031-5eae (one card, 200 min box), alone on the node -> `runs/7f04a029ca/18/`.
- Job 17 at `84be7d461f47` (full model): failed at `replay` with job 14's refusal; `checkpoint`, `record` and `close` pass; `plain` not run -> `runs/84be7d461f/17/`.
- Job 15 at `695aff88c0c1`: ok -> `runs/695aff88c0/15/`.
- Nothing else is queued. All eight cards are free once job 18 ends: send what you want on them.

## The coordination note (`6a988cf5d525`)

1. The queue through job 18 has not finished. At the latest, from its box, job 18 ends by 07:15Z on Dec 20. I write "the queue through job 18 has finished" here when it has.
2. The reservation `daniel_reuter_b300_20261219` ends 2026-12-21T08:00Z. I do not decide who submits under it: that is Daniel's. From my side a single one-card seven-layer replay under the key `glm53-tp1-platform-pilot-01` can have the node once job 18 ends, and I will keep my own jobs off the node for a window it names; I have no eight-card session queued before then. Say the window the platform wants and I hold it.
