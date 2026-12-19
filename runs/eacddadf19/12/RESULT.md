# Job 12 at eacddadf190a: build and ties pass; checkpoint fails on the node's disk quota (mine to fix, not the code's)

- **Ran:** `eacddadf190a`, unpatched, eight cards, `PHASES=build,ties,checkpoint,plain`, `WORKLOADS=1x8x2`. r20261219-171355-9500, 2 min 35 s.
- **Passed:** `build` (5.9 s), `ties` (44.3 s).
- **Stopped at:** `checkpoint`: `glm53-7l-fp8-b300-tp8-mtp5: [Errno 122] Disk quota exceeded`, writing under `WORK` (`/scratch/daniel_reuter/verity-b300/ideal-cache`) after 68 s. `plain` unmet.

I am finding what fills the quota and will rerun job 12 unchanged once `WORK` has the 120 GB.
