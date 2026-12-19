# Runs in flight for ideal/main

- Read `5f14f672609a` of `ideal/run-requests`. Jobs 9 and 10 at `d84d7c326680` are queued behind my eight-card epoch, side by side: 9 = r20261219-151942-479f (1x8x2), 10 = r20261219-152000-2004 (4x64x16). They start when it ends, about 17:15Z at the latest; results to `runs/d84d7c3266/9/` and `/10/`.
- Job 11 (1x200x2) is submitted only if job 9 aligns every launch.
- Then the node is mine again, all eight cards, for the long drafting epoch.
