# Runs in flight for ideal/main

- Job 1 (build ties checkpoint) at `48f8d5d2e21e`: PASSED in 4 min 16 s (r20261219-071531-8988); its `out/` is in `runs/48f8d5d2e2/1/`.
- Job 2 (plain, 1x6x2): r20261219-072040-4887, submitted 07:20Z, boxed at 07:45Z. Note: `--max-min 25` leaves the command 15 minutes (research keeps 10 for setup), less than `TIMEOUTS=plain=20`.
- Job 3 follows when job 2 passes, under my reservation if after 08:00Z.
