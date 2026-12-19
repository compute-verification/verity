# Job 3 at 72f2cc31fc05: record and close pass; replay runs on the card and diverges at its first launch

- **Ran:** `72f2cc31fc05`, unpatched, `PHASES="record close replay"`, `WORKLOADS=1x8x2`, one B300 card.
  r20261219-074029-f053, 9 min 30 s.
- **Passed:** `record`, `close`. The replay engine started (no out-of-memory).
- **Stopped at:** `replay`: `launch-diverged: 1x8x2@1/256: step 0 rank 0 launch 0: symbol 'aten.detach_.default'
  where the plan names 'aten.embedding.default'`.

`out/` is here whole, with `record/store/` and `replay/` (its `launches` and `site`).
