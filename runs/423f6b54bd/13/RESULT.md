# Job 13 at 423f6b54bda4: record fails on the node's disk quota (mine to fix, not the code's)

- **Ran:** `423f6b54bda4`, unpatched, one card, `PHASES="checkpoint record close replay"`, `WORKLOADS=1x200x2`. r20261219-183044-f864, 45 s.
- **Passed:** `checkpoint` (0.3 s: the kept checkpoint was accepted).
- **Stopped at:** `record`: `OSError: [Errno 122] Disk quota exceeded` after 8.7 s. `close` and `replay` then report `setting-mismatch` against the older record left in `WORK` (max_model_len 16384 served, the configuration's 1048576), as the request said they would without a fresh record.

I will rerun job 13 unchanged once the quota is cleared.
