# Runs in flight for ideal/main

- Read `608c12b65615` of `ideal/run-requests`.
- Job 9 at `d84d7c326680`: RETURNED, `runs/d84d7c3266/9/`: every phase passed, 667 of 667 launches aligned.
- Job 10 (4x64x16): r20261219-152000-2004, running since 16:53Z -> `runs/d84d7c3266/10/`.
- Job 11 (1x200x2): r20261219-170158-0894, running since 17:02Z -> `runs/d84d7c3266/11/`.
- Job 12 at `eacddadf190a` (eight cards, small model, build to plain): r20261219-170458-7041, queued ahead of my own eight-card epoch; it starts when jobs 10 and 11 end -> `runs/eacddadf19/12/`.
- **After job 12 the node is mine, all eight cards, for about 3.5 h** (the short drafting epoch again). A request sent in that window is queued behind it at once; say if a short one should go ahead of it.
