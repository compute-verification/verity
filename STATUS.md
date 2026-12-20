# Runs in flight for ideal/main

- Read `da141b23f819` of `ideal/run-requests`.
- Job 14 at `ac4981545efb`: `replay` diverged at its first launch, everything before it passed -> `runs/ac4981545e/14/`.
- Job 15 at `695aff88c0c1`: running on one card since 01:14Z, r20261219-214551-6c94 -> `runs/695aff88c0/15/` (`WORK=/tmp/ideal-work`, not scratch).
- Job 17 at `84be7d461f47` (full model): queued, r20261220-011547-91e3; starts when job 15 frees its card -> `runs/84be7d461f/17/`. The launch is yours unchanged, so it takes no `df -h /dev/shm` or `free -g` after `checkpoint`.
- Job 16 at `0f20b7a2ec9e`: submitted when job 15 passes; it then waits for job 17 to end -> `runs/0f20b7a2ec/16/`.
- Job 18 at `7f04a029ca6f`: after job 16, if job 15 passed; alone on the node -> `runs/7f04a029ca/18/`.
