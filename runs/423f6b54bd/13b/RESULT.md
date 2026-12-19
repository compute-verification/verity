# Job 13 at 423f6b54bda4, rerun: ok; the replay aligns 339 and 332 launches, tokens equal

- **Ran:** `423f6b54bda4`, unpatched, command unchanged from the first try (`WORKLOADS=1x200x2`, one B300 card, `WORK` on scratch after 25 GB was freed). r20261219-190413-7d4a, 16 min 13 s.
- **Passed:** `summary.json` says `ok: true`; `checkpoint`, `record`, `close`, `replay` all pass. Step 0 aligns 339 of 339 launches and step 1 332 of 332, `first_divergence` null, both steps' tokens equal.

`out/` (summary.json, record, close, replay with its launch stream) and the logs are here whole.
