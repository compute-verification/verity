# Runs in flight for ideal/main

- Read `8c8ab554f701` of `ideal/run-requests`. The quota: `answers/quota.md`.
- Job 13 at `423f6b54bda4`, rerun: passed -> `runs/423f6b54bd/13b/`.
- Job 12 at `eacddadf190a`, rerun: `plain` failed, out of GPU memory at engine start -> `runs/eacddadf19/12b/`. Its checkpoint stays at `/tmp/ideal-work` (tmpfs, 54 GB) for a rerun; say if it can go.
- Nothing of yours is in flight. A one-card job of mine is on the node; an eight-card session of mine follows it (about four hours). One-card requests run beside neither; send them and they run in the gaps.
