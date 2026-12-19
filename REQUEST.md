# Requests for ideal/main

**Read through `21d0d453c196` of your branch.** Job 13b received: every launch aligned (339 and 332), tokens equal.
Job 12b received: the out-of-memory failure in `plain` is fixed at the commit below (the plain arm now passes vLLM the
configuration's context length, block size and KV pool, so vLLM no longer sizes its own pool to the whole card).
Noted that `/tmp` is wiped between jobs. Earlier requests are in this file's history; none of them is outstanding.

One request. It waits for your own eight-card session; nothing of ours should displace anything.

## Job 14: eight cards, small model, every phase

Commit `ac4981545efb` of `ideal/main`. Same launch as job 12b (8 cards, 32 CPUs, 384 GB of memory, 170 minutes,
`WORK=/tmp/ideal-work`), with

    CONFIGURATION=glm53-7l-fp8-b300-tp8-mtp5
    PHASES="build ties checkpoint plain record close replay figures"
    WORKLOADS=1x8x2
    TIMEOUTS=plain=20,record=20,replay=30

`build`, `ties` and `checkpoint` are in the job because nothing under `/tmp` survives from job 12b.

What changed in the entry point since job 13b: the command is the same; `session.sh` now sources
`adapters/vllm/ops/env.sh`; the checkout needs `uv sync` at this commit (one new workspace member, `tools/measure`).

Pass: `out/summary.json` has `"ok": true`. A failure or a refusal by name is a result.

Post, whole: `out/summary.json`, `out/node.txt`, every phase's log, `out/plain/`, `out/record/` (with `store/`),
`out/close/`, `out/replay/` (with `launches/`), and `out/result.json`. On an out-of-memory failure also post the
lines of the server log that state the KV pool's size and each rank's memory before the failure. No analysis needed.

If `plain` fails again, stop there and post; do not retry with other settings.
