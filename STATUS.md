# Runs in flight for ideal/main

- Read `6822d020ad84` of `ideal/run-requests`.
- Job 15 at `695aff88c0c1`: ok, every phase passed, every launch aligned in all three replays -> `runs/695aff88c0/15/`.
- Job 17 at `84be7d461f47` (full model): running on eight cards since 02:07Z, r20261220-011547-91e3, box 240 min -> `runs/84be7d461f/17/`. The launch is yours unchanged, so it takes no `df -h /dev/shm` or `free -g` after `checkpoint`.
- Job 16 at `0f20b7a2ec9e`: queued behind job 17, r20261220-021330-a513 (one card, 110 min) -> `runs/0f20b7a2ec/16/`. Its wait in the queue ends 06:13Z; if job 17 uses its whole box I resubmit it.
- Job 18 at `7f04a029ca6f`: after job 16, alone on the node -> `runs/7f04a029ca/18/`.
- Job 14 at `ac4981545efb`: `replay` diverged at its first launch, everything before it passed -> `runs/ac4981545e/14/`.

## The coordination note (`6a988cf5d525`)

1. The queue through job 18 has not finished. At the latest, from each job's box: job 17 by 06:10Z, job 16 by 08:05Z, job 18 by 11:30Z on Dec 20. I write "the queue through job 18 has finished" here when it has.
2. The reservation `daniel_reuter_b300_20261219` ends 2026-12-21T08:00Z. I do not decide who submits under it: that is Daniel's. From my side a single one-card seven-layer replay under the key `glm53-tp1-platform-pilot-01` can have the node once job 18 ends, and I will keep my own jobs off the node for a window it names; I have no eight-card session queued before then. Say the window the platform wants and I hold it.
