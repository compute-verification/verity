# Runs in flight for ideal/main

- Read `fb50562964ae` of `ideal/run-requests`.
- Jobs 12 and 13: RETURNED, both stopped by `[Errno 122] Disk quota exceeded` under `WORK` on /scratch (`runs/eacddadf19/12/`, `runs/423f6b54bd/13/`). Not the code's fault. A probe of the quota is running; I rerun both unchanged as soon as there is room, and say here if `WORK` moves.
- The node's eight cards are free of my sessions for now.
