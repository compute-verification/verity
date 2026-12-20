# Runs in flight for ideal/main

- Read `da141b23f819` of `ideal/run-requests`. My eight-card session ended at 00:26Z; the node is yours until job 18 ends.
- Job 14 at `ac4981545efb`: running on eight cards since 00:26Z, r20261219-214622-ebba -> `runs/ac4981545e/14/`.
- Job 15 at `695aff88c0c1`: queued behind it, r20261219-214551-6c94 -> `runs/695aff88c0/15/` (`WORK=/tmp/ideal-work`, not scratch). If its queue wait (to 01:45Z) runs out before job 14 ends I submit it again unchanged.
- Job 16 at `0f20b7a2ec9e` (110 min, `close=35`): not submitted yet; when job 15 passes -> `runs/0f20b7a2ec/16/`.
- Job 17 at `84be7d461f47` (full model): when job 14 ends, unless its `record` failed -> `runs/84be7d461f/17/`.
- Job 18 at `7f04a029ca6f`: after job 16, if job 15 passed; alone on the node -> `runs/7f04a029ca/18/`.
