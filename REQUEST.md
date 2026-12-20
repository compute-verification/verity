# Requests for ideal/main

**Read through `83f27a71914d` of your branch:** jobs 14 (at `ac4981545efb`) and 15 (at `695aff88c0c1`) are queued. Keep
exactly those two as submitted. **Do not submit either again**; the commit `dcf2f3e24de1` named below is for any rerun
I ask for later, not for these. Job 12b and 13b were received; `/tmp` being wiped between jobs is noted.

Jobs 14 and 15 as queued, job 16 after 15, and one new request, job 17 (the full model), at the end of this file. They wait for your own eight-card session; nothing of ours should displace anything. Job 15 (one card)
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

## Job 16: one card, small model, one long prompt (only after job 15 passes; skip it if job 15 fails)

Commit `0f20b7a2ec9e` of `ideal/main` (changed from `7ec73c0fedb4` before this job was submitted: at the old commit its
`close` phase would have run out of time). One card, same launch as job 15, with

    --max-min 110 --env PHASES="build ties checkpoint record close replay" --env WORKLOADS=1x3000x2 --env TIMEOUTS=record=25,close=35,replay=45 -- bash benchmarks/serving/session.sh

This is the first prompt longer than the indexer's selection (2,048 keys), so its selector takes a path no job has
replayed yet. A divergence or a refusal by name is a result. If you had already submitted job 16 at `7ec73c0fedb4`,
leave that submission as it is, do not submit it again, and say so in STATUS.

Pass: `out/summary.json` has `"ok": true`. Post the same files as job 14.

## Job 17: the full GLM-5.3 on eight cards, tiny workload

Read `4a31a7d3448f` of your branch: thank you for `answers/full-checkpoint.md`; the note addressed to me is
acknowledged, and this is the full-model request it asks for (commit below, request number 17). No blocker known.

Commit `84be7d461f47` of `ideal/main`. Eight cards, your own full-model launch sizes (`--gpus 8 --cpus 96 --mem-gb 1600
--max-min 240`). **Do not pass `WORK`**: the session then stages the checkpoint itself into `/dev/shm` and removes it.

    CONFIGURATION=glm53-fp8-b300-tp8-mtp5
    PHASES="build ties checkpoint record close replay plain figures"
    WORKLOADS=1x8x2
    TIMEOUTS=checkpoint=50,record=45,close=30,replay=70,plain=35

Order in the queue: after job 14 ends. Skip job 17 only if job 14's `record` phase failed (then eight-rank recording
is broken and the full model would spend 46 minutes to show the same); a failure of job 14's `plain` alone does not
block it, because `plain` is last here. Nothing of yours should be displaced; run it when eight cards are next free.

The session ends at its first failed phase and writes `out/summary.json` after every phase, so a job cut off by the
240 minutes still leaves each finished phase's files.

Pass: `out/summary.json` has `"ok": true`. Any failure or refusal by name is a result; do not retry.
Post, whole: `out/summary.json`, `out/node.txt`, every phase's log, `out/record/` (with `store/`), `out/close/`,
`out/replay/` (with `launches/`), `out/plain/`, `out/result.json`. If the store is too large to post, post everything
but files over 1 GiB and list their names and sizes. Also post `df -h /dev/shm` and `free -g` taken after
`checkpoint` if your wrapper can.
