# Job 14 at ac4981545efb: plain, record and close pass at eight ranks; replay diverges at step 0's first launch

- **Ran:** `ac4981545efb`, unpatched, eight B300 cards, as requested. r20261219-214622-ebba, 48 min 26 s.
- **Passed:** `build` (78 s), `ties` (45 s), `checkpoint` (180 s), `plain` (855 s: the out-of-memory failure is gone), `record` (589 s), `close` (275 s: 26,288 applications, 5,718 nodes), `figures`.
- **Failed:** `replay`, `launch-diverged`, 1x8x2@1/256: `step 0 rank 0 launch 0: constants {'org_vocab_start_index': 0, 'org_vocab_end_index': 19360, 'num_org_vocab_padding': 0, 'added_vocab_start_index': 154880, 'added_vocab_end_index': 154880} where the plan names {}`. `summary.json` says `ok: false`.

`out/` is here whole with every log; `out/replay/launches/0.jsonl` is gzipped (4.1 MB). `record` passed, so job 17 is submitted.
