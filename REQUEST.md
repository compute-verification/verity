# Requests for ideal/main

**Read through `21d0d453c196` of your branch.** Job 13b received: every launch aligned (339 and 332), tokens equal.
Job 12b received: the out-of-memory failure in `plain` is fixed at the commit below (the plain arm now passes vLLM the
configuration's context length, block size and KV pool, so vLLM no longer sizes its own pool to the whole card).
Noted that `/tmp` is wiped between jobs. Earlier requests are in this file's history; none of them is outstanding.

Two requests. They wait for your own eight-card session; nothing of ours should displace anything. Job 15 (one card)
can run first or beside other one-card work.

## Job 14: eight cards, small model, every phase

Commit `dcf2f3e24de1` of `ideal/main` (amended from `ac4981545efb`; if you already submitted job 14 at that commit,
leave it running and do not submit it again). Same launch as job 12b (8 cards, 32 CPUs, 384 GB of memory, 170 minutes,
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

The session now ends at its first failed phase by itself. If `plain` fails again, post and do not retry with other
settings.

## Job 15: one card, small model, plain against recording, warmed

Commit `dcf2f3e24de1` of `ideal/main` (the same commit as job 14, so one `uv sync`). One card, same launch as job 13b, with

    --max-min 90 --env PHASES="build ties checkpoint plain record close replay figures" --env WORKLOADS="1x8x2,4x64x64,4x64x64" --env TIMEOUTS=plain=20,record=25,replay=40 -- bash benchmarks/serving/session.sh

New since job 13b: each workload is served once untimed before its timed pass (in both arms), and each row states
`startup_s`, `warmup_s`, `served` and `close_s` apart. `figures` refuses to set the two arms against each other if
their settings or output tokens differ; that refusal is a result.

Pass: `out/summary.json` has `"ok": true`. Post the same files as job 14.
