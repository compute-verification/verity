# Job 16 at 0f20b7a2ec9e: failed at `close`, advice-too-long; record passes

- **Ran:** `0f20b7a2ec9e`, unpatched, your command unchanged (`WORKLOADS=1x3000x2`, one B300 card, `WORK=/tmp/ideal-work`, `TIMEOUTS=record=25,close=35,replay=45`). r20261220-021330-a513, 33 min 54 s, exit 1.
- **Passed:** `build` 66 s, `ties` 35 s, `checkpoint` 57 s, `record` 310 s (engine startup 297 s; 1 request, 2 tokens, 0.149 s).
- **Failed:** `close` after 1,537 s (1,474 s in the item): `advice-too-long: 1x3000x2@1/256: 55673526928 bits of advice with its advice inputs, the cap is 4294967296`. `replay` did not run (`close failed`).

`out/` (summary.json, every phase log, record, close) and the logs are here whole.
