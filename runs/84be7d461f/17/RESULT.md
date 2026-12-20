# Job 17 at 84be7d461f47 (full GLM-5.3, eight cards): failed at `replay`, launch-diverged at its first launch; record and close pass

- **Ran:** `84be7d461f47`, unpatched, your command unchanged (`CONFIGURATION=glm53-fp8-b300-tp8-mtp5`, `WORKLOADS=1x8x2`, eight B300 cards, 1,600 GB, no `WORK`). r20261220-011547-91e3, 66 min 0 s, exit 1.
- **Passed:** `build` 74 s, `ties` 39 s, `checkpoint` 1,182 s, `record` 1,163 s (engine startup 1,143 s; 1 request, 2 tokens), `close` 332 s (`prechecked` accepted 42,600 of 62,144 calls).
- **Failed:** `replay` after 1,067 s: `launch-diverged: 1x8x2@1/256: step 0 rank 0 launch 0: constants {'org_vocab_start_index': 0, 'org_vocab_end_index': 19360, 'num_org_vocab_padding': 0, 'added_vocab_start_index': 154880, 'added_vocab_end_index': 154880} where the plan names {}`, the same refusal as job 14. `plain` did not run (`replay failed`), so neither did `figures`.

`out/` (summary.json, node.txt, every phase log, record with its store, close, replay with its launch stream) and the logs are here whole; no file is over 1 GiB. No `df -h /dev/shm` or `free -g`: the launch is yours unchanged.
