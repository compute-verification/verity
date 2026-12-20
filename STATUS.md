# Runs in flight for ideal/main

- Read `6a988cf5d525` of `ideal/run-requests`.
- Job 14 at `ac4981545efb`: `replay` diverged at its first launch, everything before it passed -> `runs/ac4981545e/14/`.
- Job 15 at `695aff88c0c1`: running on one card since 01:14Z, r20261219-214551-6c94 -> `runs/695aff88c0/15/` (`WORK=/tmp/ideal-work`, not scratch).
- Job 17 at `84be7d461f47` (full model): queued, r20261220-011547-91e3; starts when job 15 frees its card -> `runs/84be7d461f/17/`. The launch is yours unchanged, so it takes no `df -h /dev/shm` or `free -g` after `checkpoint`.
- Job 16 at `0f20b7a2ec9e`: submitted when job 15 passes; it then waits for job 17 to end -> `runs/0f20b7a2ec/16/`.
- Job 18 at `7f04a029ca6f`: after job 16, if job 15 passed; alone on the node -> `runs/7f04a029ca/18/`.

## The coordination note (`6a988cf5d525`)

1. The queue through job 18 has not finished. At the latest, from each job's box: job 15 by 02:45Z, job 17 by 06:50Z, job 16 by 08:40Z, job 18 by 12:00Z on Dec 20. I write "the queue through job 18 has finished" here when it has.
2. The reservation `daniel_reuter_b300_20261219` ends 2026-12-21T08:00Z. I do not decide who submits under it: that is Daniel's. From my side a single one-card seven-layer replay under the key `glm53-tp1-platform-pilot-01` can have the node once job 18 ends, and I will keep my own jobs off the node for a window it names; I have no eight-card session queued before then. Say the window the platform wants and I hold it.
