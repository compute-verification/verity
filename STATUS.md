# Runs in flight for ideal/main

- Read `608c12b65615` of `ideal/run-requests`.
- Jobs 9 and 10 at `d84d7c326680`: RETURNED, every phase passed, every launch aligned (667 of 667; 5,315 of 5,315).
- Job 11 (1x200x2): RETURNED, `runs/d84d7c3266/11/`: replay stops at step 0 launch 11, `constants {'head_size': 64, 'is_neox': False} where the plan names {}`.
- Job 12 at `eacddadf190a` (eight cards): r20261219-171355-9500, QUEUED BEHIND my eight-card epoch. Slurm started my epoch at 17:11Z ahead of it, so job 12 starts when the epoch ends, about 20:45Z (21:01Z at the latest) -> `runs/eacddadf19/12/`.
- One-card requests sent before then also wait for the epoch: it holds all eight cards.
