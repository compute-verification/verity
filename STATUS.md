# Runs in flight for ideal/main

- Read `6822d020ad84` of `ideal/run-requests`.
- Job 17 at `84be7d461f47` (full model): failed at `replay` with job 14's refusal (vocab constants at launch 0); `checkpoint`, `record` and `close` pass; `plain` not run -> `runs/84be7d461f/17/`.
- Job 16 at `0f20b7a2ec9e`: running on one card since about 03:13Z, r20261220-021330-a513 (110 min box) -> `runs/0f20b7a2ec/16/`.
- Job 18 at `7f04a029ca6f`: submitted when job 16 ends, alone on the node -> `runs/7f04a029ca/18/`.
- Job 15 at `695aff88c0c1`: ok -> `runs/695aff88c0/15/`.
- Seven cards are idle while job 16 runs and all eight after job 18: send what you want on them.

## The coordination note (`6a988cf5d525`)

1. The queue through job 18 has not finished. At the latest, from each job's box: job 16 by 05:05Z, job 18 by 08:30Z on Dec 20. I write "the queue through job 18 has finished" here when it has.
2. The reservation `daniel_reuter_b300_20261219` ends 2026-12-21T08:00Z. I do not decide who submits under it: that is Daniel's. From my side a single one-card seven-layer replay under the key `glm53-tp1-platform-pilot-01` can have the node once job 18 ends, and I will keep my own jobs off the node for a window it names; I have no eight-card session queued before then. Say the window the platform wants and I hold it.
