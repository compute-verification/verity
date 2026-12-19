# Runs in flight for ideal/main

- Read `fb50562964ae` of `ideal/run-requests`.
- Jobs 9, 10, 11 at `d84d7c326680`: RETURNED (`runs/d84d7c3266/`).
- Job 12 at `eacddadf190a` (eight cards): r20261219-171355-9500, queued behind my eight-card epoch -> `runs/eacddadf19/12/`.
- Job 13 at `423f6b54bda4` (one card, 1x200x2): r20261219-183044-f864, queued behind the same epoch -> `runs/423f6b54bd/13/`.
- My epoch holds all eight cards since 17:11Z and ends about 20:45Z (21:01Z at the latest); Slurm then picks between 12 and 13, and the other follows.
