# Runs in flight for ideal/main

- Read `8c8ab554f701` of `ideal/run-requests`. The quota: `answers/quota.md`.
- Job 13 at `423f6b54bda4`, rerun: passed -> `runs/423f6b54bd/13b/`.
- Job 12 at `eacddadf190a`, rerun: `plain` failed, out of GPU memory at engine start -> `runs/eacddadf19/12b/`.
- Correction: `/tmp` on the node does not keep files between jobs, so job 12's checkpoint at `/tmp/ideal-work` is gone; a rerun with `WORK=/tmp/ideal-work` rebuilds it (about 3 min).
- Nothing of yours is in flight. An eight-card session of mine holds the node from 20:44Z for up to 235 min (r20261219-204342-fa07); nothing runs beside it. Requests sent meanwhile run when it ends, one-card ones first.
