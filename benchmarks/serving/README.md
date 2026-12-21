# Comparing vLLM serving with and without recording

GLM-5.3 serves requests through vLLM while the [adapter](../../adapters/vllm/README.md)
records the scheduler's decisions. **Can a second engine reproduce the
recording? How much serving capacity does recording cost at the same latency
limits?** A run can answer one question without answering the other.

## Start here

- **No GPU needed.** [Preview the requests](#rehearse-requests-on-cpu), then
  [run the simulated server tests](#try-it). Both use the benchmark's own code.
- **Review a run.** [Analyze its phase files](#analyze-a-published-session-on-cpu).
  Start with exclusions. An equal number of completions can hide different tokens.
- **Trace a mismatch.** Follow [one plan from the scheduler to the second engine](../../adapters/vllm/README.md#how-it-works).
  Find the first differing step, rank and launch before aggregating the run.
- **Measure overhead.** [Choose the stock scheduler](#calibrate-the-stock-scheduler),
  [match warm trials](#warm-engines-and-prefix-reuse) and
  [compare offered rates](#compare-a-grid-of-offered-rates).

## Review status

The recording, close and replay paths are implemented for the
[listed configurations](../../adapters/vllm/README.md#status).
Full-model recovery across replay blocks and sustained capacity relative to
optimized stock remain open checks. The seven-layer model exercises the same
draft and cache paths with generated weights. It cannot establish full-model
behavior across ranks.

| Question | Evidence to require |
| --- | --- |
| Did the recording close? | Every measured epoch has a complete compiler plan bound to the recorded advice. Report circuit precheck acceptances and refusals separately. |
| Is replay exact? | Match HTTP token IDs to recorded emissions per request, then match tokens and every planned launch on every rank at every step. Require nonempty evidence. |
| Did active requests survive a checkpoint? | [Require each completion to span replay blocks](#checkpoint-and-resume). Check simultaneous draft verification and, for turnover, a new arrival joining a continuing request. |
| What does recording cost? | Compare repeated, matched requests on warm engines. Use `plain` for stock, `settings` for the configured engine without recording and `record` for the same engine settings with recording. |

For the serving comparison, keep startup, warmup, drain, close and replay outside
the [measurement window](#fixed-observation-window). Measure successful output
tokens per second, p95 time to first token and p95 time per subsequent token at equal
offered load. A growing queue or unstable output IDs leave the comparison open.
[Replay timing](#replay-timing) answers a separate resource question.

## Rehearse requests on CPU

From the repository root in the project environment, preview two repeats on
one engine per configuration. `3x16x4` means three requests, each with a 16-token prompt
and four output tokens. The command prints the plan without loading weights.

~~~sh
python -m benchmarks.serving.traffic --vocabulary 154880 --workloads 3x16x4,3x16x4 \
  --response-mode stream --prefix-policy isolated
~~~

The preview reports engine order, occurrence, counts, dataset identity, final arrival and SHA-256 digests.
Compare `requests_sha256` and `warmup_sha256` with each arm's corresponding rows. These cover
ordered wire bodies (excluding the machine-local model path) and arrival offsets when paced.
With isolated prefixes the wire hashes change between repeats. The hashes before isolation
should agree for identical inputs. Output equality still requires the actual token IDs.

`traffic.py` owns request preparation, grouping and hashing. `protocol.py` owns CLI options,
engine invocation arguments and window rules. `benchmark.py` owns engine lifetime and records
the evidence from the same preparation path. `session.py` validates the workload list before
starting the build or staging the checkpoint.

### Readable first-token control

Uniform random token IDs are useful for shape stress but can include control tokens.
To isolate content, compare identical `Rx256xO` plans under the default `original` profile
and `--prompt-profile shipping` (shell variable `SERVING_PROMPT_PROFILE`). The latter
asks which city a truck is headed to using a synthetic 16-row shipping manifest. It
uses the same prompt length, request seed, output budget, arrival times and cache policy.
The reference city with its leading space encodes as one ordinary token after the question.
A generation budget of one tests the first output token. Longer budgets continue past the
reference answer. Use this control to test repeatability. Quality and representative traffic require separate tests.

~~~sh
python -m benchmarks.serving.traffic --vocabulary 154880 --tokenizer DIR/tokenizer.json \
  --workloads 1x256x1,8x256x1,1x256x1,8x256x1 --prompt-profile shipping \
  --prefix-policy isolated --response-mode stream
~~~

Run the round-trip regression with `python -m pytest tests/benchmarks/serving/test_prompts.py --glm53-tokenizer DIR/tokenizer.json`.
Both readable profiles need the `tokenizers` package and the pinned GLM-5.3 tokenizer for CPU preview.
The live runner reads it from the checkpoint. A mismatched file, wrong shape or special token
fails the run. The profile is part of launch provenance. Uniform and readable passes cannot
form a performance pair.

### Multi-token extraction control

Use `--prompt-profile extract` with `Rx256x32` to ask for all 16 destinations in
dock order. For identical source tokens, `shipping` and `extract` use the same
manifest. Only the question and answer prefix change. The pinned tokenizer must
encode the prompt in 256 tokens and the reference list in 32 more, including
the final period. The reference checks the fixture. It never enters the request,
constrains generation or substitutes for comparing the actual emitted token IDs.
A stable wrong answer can still pass a repeatability check.

~~~sh
python -m benchmarks.serving.traffic --vocabulary 154880 --tokenizer DIR/tokenizer.json \
  --workloads 1x256x32,1x256x32,1x256x32 --prompt-profile extract \
  --prefix-policy isolated --response-mode stream
~~~

For closed-loop latency, add `--max-concurrency 1` to both the traffic preview
and `session.py job`. For example, `8x256x32` becomes `8x256x32@1/256`.
Each pass still serves eight distinct prompts. With no scheduled arrivals, the
next request starts after the previous one finishes. This measures sequential
service latency, not peak throughput. The limit never increases an existing
`@C` value and leaves vLLM batching settings unchanged. With scheduled traffic,
the client may queue requests, so check dispatch lag before interpreting latency.

### Comparing prompt profiles

To test whether repeat drift depends on input content, pass one profile per workload.
This example runs four conditions in forward then reverse order on one engine per arm.
Each condition has two timed repeats and two independent warmups. The default profile
keeps its existing workload name. Readable workloads add `-shipping` before any rate
suffix, so repeat matching and cache namespaces distinguish them.

~~~sh
python -m benchmarks.serving.traffic --vocabulary 154880 --tokenizer DIR/tokenizer.json \
  --workloads 1x256x1,8x256x1,1x256x1,8x256x1,8x256x1,1x256x1,8x256x1,1x256x1 \
  --prompt-profile original,original,shipping,shipping,shipping,shipping,original,original \
  --prefix-policy isolated --response-mode stream
~~~

For a live comparison, pass the same plan to the session. Standalone strict figures
also need the profile plan. Inspect repeat stability within each condition before
interpreting differences between arms. Two repeats can expose a mismatch. They
provide little information about its frequency.

For a stock-only diagnostic, run `session.py job` with `--require-stable-stock`,
`--phases "build ties checkpoint plain"`, and at least two passes of each condition.
The session checks launch arguments, workload order, warmup evidence, request fingerprints
and ordered completion token digests before removing scratch. With isolated prefixes
every warmup and timed wire digest must be unique. A failed check such as
`stock-drift-1-4` means timed outputs varied for the first and fourth distinct
conditions in engine order. In the example those are random single-request and
readable eight-request passes. An invalid or incomplete series cannot establish
drift. A clean run establishes repeatability only for its observed trials.
After stable repeats, isolated unpaced fixed-size synthetic trials also compare
the first request alone and under concurrency on the same engine. The prompt
profile and lengths must match. The first request fingerprint must agree before
salting. `stock-load-1-2` means its ordered completion changed between those
conditions. Each pair needs stable repeats on both sides. For example,
`stock-drift-1-load-3-4` reports instability in condition 1 and a load-dependent
difference between stable conditions 3 and 4. No comparison involving condition 1
is inferred. The run fails on either finding. Long failure lists exceeding 40
characters collapse to `stock-multiple-failures`. These observations cannot
identify the server's internal batch or the cause.
Use `--require-paired` separately for performance comparisons.

### Diagnose first-token instability

For a local stock server launched by `benchmark.py plain`, add `--probe-margins`
to a repeated, isolated, unpaced `RxPx1` plan with one boundary interval.
After all timed trials the same server receives one extra pass per occurrence,
in the original order. These passes request two top log probabilities, full
responses and token-ID labels with fresh cache salts. They have no timing rows.

`plain.json` stores the aggregate `margin_probe` by workload. The gap in natural
log units is the selected log probability minus the largest competing one.
`changes_from_first_probe` counts changed winners at matching request positions
relative to the first diagnostic pass. `max_gap_in_changed_pairs` considers both
sides of those changes. `different_from_timed` compares each diagnostic winner
to the corresponding timed output. A mismatch limits what the diagnostic can
explain about the original serving path. Even agreement cannot establish the
cause of drift. Missing candidate evidence fails the requested probe while
preserving the timed rows. No probe result qualifies a performance estimate.

## Interleaved control

`verity bench serving --configuration C --checkpoint DIR [--arm A --dataset D --passes N --selectors BUILD
--stock-topk BUILD]` rotates the order of stock, the selected arm and a second stock control.
Each run starts a fresh engine. Within each pass, ordered request fingerprints and generated
token IDs must match across arms. Across passes, each arm must reproduce its own requests and
outputs, even if both controls drift together. A single pass cannot establish repeatability.

The guard reports control ratios. A passing measurement emits one `throughput_ratio` and
`latency_p90_ratio` sample per pass, each relative to stock. `OUT/parts.json` retains the
observations for `verity bench proving --served OUT`. Paced throughput includes scheduled idle time.

- `stock` runs the two stock controls.
- `settings` adds the configuration's settings and pins.
- `recording` also records each pass in a separate epoch. The guard checks close, replay,
  token equality and complete launch coverage on every rank.
- `commitments`, `pouw`, `memory`, `attester` and `all` report their missing integrations.

## Serving phases

Run individual phases from the repository root with the checkout on `PYTHONPATH`. Use separate
output directories for each run.

~~~sh
python benchmarks/serving/benchmark.py plain  --configuration C --checkpoint DIR --stock-topk BUILD --out OUT
python benchmarks/serving/benchmark.py settings --configuration C --checkpoint DIR --out OUT
python benchmarks/serving/benchmark.py record --configuration C --checkpoint DIR --store STORE --out OUT [--workloads LIST]
python benchmarks/serving/benchmark.py close  --store STORE --out OUT              # no GPU
python benchmarks/serving/benchmark.py replay --store STORE --checkpoint DIR --out OUT [--blocks I,J|all]
python benchmarks/serving/benchmark.py align  --launches OUT/launches/N.jsonl --store STORE --out OUT   # no GPU
python benchmarks/serving/benchmark.py figures --store STORE --plain OUT/plain.json --settings OUT/settings.json --out OUT
~~~

### Local HTTP listener

The parent reserves a loopback TCP port before spawning the API server. The
child inherits only that listener from the launcher alongside standard I/O
and passes it directly to the pinned vLLM single-worker API. Port zero lets
the OS choose. An occupied explicit port fails before any worker launches.
Health probes go directly to the same loopback endpoint. Each engine uses
its own HTTP/1.1 connection pool. The listener contract covers the benchmark
HTTP service only. GPU assignment, internal distributed sockets, scratch
budgets and cache isolation remain separate prerequisites for colocated runs.

### Checkpoint and resume

For a checkpoint and resume test, pass `--resume-every 4` to `session.py job`
with e.g. `--phases "record close replay" --workloads 1x16x24,4x64x24`
after staging the checkpoint and selectors. Use workloads without an explicit
`/EVERY_STEPS`. One recording engine serves both workloads with a boundary
every four scheduled steps. One replay engine restores each block in turn.
Replay checks the interval against the close plan and requires **each**
measured HTTP completion to emit tokens in at least two blocks. A boundary
control request cannot satisfy the check. A short completion entirely inside
one block fails this test even if replay matches its tokens. The same audit
can run with `benchmark.py replay --resume-every 4` on a complete closed store.

For a session that records its own epochs, add `--compile-once` to `session.py job`
with consecutive `close replay` phases. Each epoch is fully compiled and its
close result published before the second engine replays that epoch. The
next epoch can then reuse the compiler's definitions. Only one compiled
epoch stays live. Both phases run in the replay process with the sum of their
time limits. The close duration measures compilation and precheck. Replay gets
the remaining wall time, including engine startup and report I/O. An interrupted
session with an incomplete close report fails both phases.

For the same behavior on a complete recording, use `benchmark.py replay` with
`--close-out DIR` and fresh output directories. This mode checks the recording
plan, compiles each epoch from its advice and checks the replay against that
fresh close. It cannot select a subset of epochs or consume a prior close report.
Use the separate commands for independent compilation or CPU-only close.

Use `--sample-storage` on a diagnostic session for `out/storage.json`.
The session parent samples filesystem capacity at startup, every five seconds
and before cleanup. Scratch, shared memory and output space can overlap.
Their sampled peaks include unrelated activity and can miss short allocations.
Use the initial and minimum available bytes for planning. Never sum the
three readings or infer a quota or per-job usage from them.

`private_directories` samples allocated regular-file blocks in this session's
scratch and its temporary checkpoint directory. Hard links count once per
directory tree. Symlinks, external caches, pre-existing checkpoints and open
files that have been unlinked are excluded. Failed scans increment the error
count. The sampled high-water mark is a lower bound. Keep this diagnostic
off for isolated performance measurements.

`workers` records each recording or replay process at its first worker
check. It reports rank, CPU affinity count, the smallest visible finite
cgroup v2 memory limit in bytes and SHA-256 of the 16 assigned CUDA device
UUID bytes. No PID or raw UUID is included. Missing rows, null device hashes
and null limits leave the corresponding check unresolved. Compare the TP1
record and replay hashes within each job, then compare between jobs with
confirmed overlap. Independently check scheduler and device confinement.
Neither a host inventory nor a memory limit proves isolation.

Add `--require-decode-batch` to the session to test concurrent speculative
decoding. After successful replay the session reads the same closed advice
and writes `decode_batches.json`. Each measured workload must reach its
requested concurrency in at least two different replay blocks. A request
counts once per step when the scheduler verified drafts, even if none were
accepted. Prompt rows, boundary probes, launch padding and placeholder
drafts for a one-token prefix-cache suffix add nothing. A
shortfall fails the phase as `decode-batch-short` while preserving the
individual replay verdicts. This measures whether the test reached a chosen
width. A saturation study still needs a load sweep.

Use `--require-turnover` to require the same width check plus a change in
membership across replay blocks. For example, try
`--workloads 3x16x20-40 --max-concurrency 2 --resume-every 4`. Count a
replacement once when it arrives after a measured request finishes normally
and verifies drafts with a continuing request in a later block. That continuing
request must have verified drafts with the finished request in the earlier
block. Both steps must reach the requested width. Separate waves and changes
in row order alone fail this check. `decode_batches.json` reports the number
of distinct replacement requests without their identifiers.

This exercises preemption, KV restoration and tail recomputation. It does
not imply a cache hit, peak batch size or a throughput result. The streaming
`--window` option measures a time interval and is independent of replay blocks.

When a session runs close followed by replay, a successful replay also requires the
published close plan to agree with every reported rank and step. Before scratch cleanup
the session checks the recording plan, advice digests, measured epochs and ordered HTTP
outputs against emitted tokens. The replay phase reports `no-evidence` if this audit fails,
even when the engine itself returned success. Its epoch rows remain available for diagnosis.
If some measured epochs exceed the advice limit and all others close successfully,
a session with its own recording and a requested replay still checks the successful
epochs. Each refused epoch retains its position with `ran=false` and no rank evidence.
Both phases and the job fail. The remaining epochs must match their individual
close plans, stored advice and HTTP emissions. Other close failures stop subsequent replay. With `--compile-once`, already replayed epochs retain their verdicts.

Standalone replay can run without a published close. Use the offline report to check
coverage in that case.

`plain`, `settings` and `record` (`SERVED`) each serve with what the one before it serves with and one thing more, so
the cost splits in two: plain to settings is what serving replayably costs (the configuration's environment, engine
settings and pins, armed as a second engine arms them), settings to record what recording it costs. They serve a list of workloads (`DATASET[:SPLIT][@C][/E]`: an input dataset by name, or `RxPxO`, a
token-requests dataset of R requests of P prompt tokens decoding O, P or O a range `LO-HI` for requests of mixed sizes, read through `benchmarks/workload.py`;
concurrency, all of its requests by default; steps between recorder boundaries; default smallest first, `1x8x2,...`)
on one engine start per boundary interval in each arm, each workload its own epoch closed by serving before
the next; a refused workload leaves the rest to run, an engine that died ends the list. `close` compiles each epoch from the store's files alone; `replay` replays each
on one second engine and writes its launch stream (`launches/N.jsonl`: each launch's signature and storages, and the
values the replay engine kept for alignment and token checks,
including those an early divergence left unread, or the refusal for a missing or oversized value); `align` aligns from that stream with no engine. Each writes
`OUT/<command>.json`, a row a workload or epoch (ran, pass, reason, detail, seconds), and `record` copies the store's
files `close` and `align` read (advice, emitted tokens, each following boundary 0's index; [publisher](artifacts.py)) into `OUT/store`.
The publisher skips private subtrees and replaces files atomically. During a session, it reuses a copy only while both source and destination file identities, sizes and timestamps remain unchanged. The replay checks still read and verify the posted bytes.
The offline reader accepts both `N.jsonl` and `N.jsonl.gz`. It consumes the stream in order, keeping the current
step's reads and one following record. For a quick offline diagnosis, `align --plans-only` reads the same closed advice and following boundary and checks
the same launches and token values. Its row says `plans_only: true`. It skips circuit emission and the additional
advice charged by emission. Use `close` for those checks and the independent circuit precheck.

A workload's row keeps its times apart: `startup_s` (the engine's start to ready), `warmup_s` (its shape served once with the next
seed's requests, so that what its sizes compile is compiled; the recording arm's warm-up is an epoch of its own that `close` and
`replay` leave out; `--no-warmup` serves cold), `served` (the timed pass) and `close_s`; `replay` times its own rows.
`figures` writes each workload's figures to `OUT/result.json`, with one entry per trial.
Per-trial ratios and workload medians both require at least two warmed pairs, the full declared workload
plan, matching requests, stable ordered token IDs across repeats and arms, and the same checks as the offline report.
An ineligible series retains its trials and lists the reasons in `recording_excluded` or `settings_excluded`.
At a fixed offered rate both use `delivered_throughput_ratio` with the arm prefix.
Each trial says whether every request's output is the same in an arm and plain (`outputs_equal`, `first_output_mismatch` for
record; `settings_outputs_equal`, `settings_first_output_mismatch`): the SHA-256 digest of each request's ordered
completion token IDs. Missing IDs or disagreement with completion counts fail the pass. Client hashing and validation
follow the timed requests. The benchmark guard requires matching outputs, complete launch alignment and equal replay
tokens on every step for a recording comparison.
It refuses arms whose provenance (commit, configuration, seed, engine sizes) differs, and a trial whose two arms served other
requests or another number of output tokens.

By default the plain arm is stock vLLM: the configuration's build and checkpoint with the model's own arguments (tensor
parallel size, KV dtype, drafting), the configuration's sizes the memory rule reads (context length, KV block size
and pool, requests and tokens a step: with the pool left to vLLM's memory profile the engine's warm-up finds no room
for the indexer's decode logits) and vLLM's defaults for the rest, with none of the adapter's environment, other
engine settings, pins or plugin. With `--stock-topk DIR` its `cooperative_topk` is vLLM's own, unmodified, compiled for the
card (`build_ext.py --stock`, `dsa_topk`'s `stock-rebuilt`), because the pinned wheel holds no image of it for a B300
(compute capability 10.3), on which stock vLLM's engine dies in its warm-up.

### Calibrate the stock scheduler

`--stock-scheduler matched` keeps the configured sequence and batched-token limits.
`--stock-scheduler default` omits both flags for stock and its control, letting the pinned
vLLM version select them. The session wrapper accepts `SERVING_STOCK_SCHEDULER=default`.
Specify the same policy on all phases that serve requests. It is part of shared provenance.
Settings and recording retain their original limits. Both stock policies keep the context
length, KV block count and size, TP width, dtype, draft method and seed unchanged.
The [policy](baseline.py) checks requested launch arguments. Collect resolved limits from
engine startup logs before drawing conclusions about what changed.

Calibrate with the stock-only interleaved arm on separate traffic. Compare repeated
warmed results and control drift at common latency limits, then freeze the winner for
held-out workloads. A successful launch with vLLM batch defaults alone establishes no
speed advantage. The sweep rejects mixed policies.

| figure | is | its parts in `OUT/result.json` |
| --- | --- | --- |
| `settings_throughput_ratio` | tokens a second under the configuration's settings and pins with no recorder, over tokens a second plain, on the same requests and seed | `plain`, `settings` |
| `recording_throughput_ratio` | tokens a second recording, over tokens a second plain, on the same requests and seed | `plain`, `recording`, `cost` |
| `aligned_launches_ratio` | launches the second engine made as planned, before each step and rank's first divergence, over launches planned | `aligned`: each (replay block, step, rank) with its first divergence and whether its tokens are the served ones |
| `prechecked_calls_ratio` | calls whose template the proof backend's precheck accepts, over calls | `prechecked`: the calls refused by each condition, and each refused template's message |

The replay and the precheck are measured from the plans alone (`verity_vllm.adapter.aligned`, `prechecked`), so they
run where the circuit is refused (`circuit_refused`); the blocks asked for (`--blocks`) are materialized, each alone,
only where it is not. It needs vLLM on the configuration's cards and the tree on `PYTHONPATH`
(`adapters/vllm/ops/env.sh`), not `verity-vllm` installed: `OUT/site` declares the adapter's plugin to vLLM, and a
recording arm whose engine core ran no recorder is refused.

`close` and `replay` fail if the store holds no epoch. Both `replay` and offline `align` compare the returned
rows with the compiler's launch plan. Every planned step needs one row per rank in the expected replay
block, with a positive launch count that matches the plan. Ranks must agree on how many tokens they
checked. A missing step or inconsistent coverage yields `no-evidence`, even if the observed totals agree.

If an unexpected exception interrupts alignment, the epoch fails and `aligned.incomplete` is true.
The report retains completed rank checks, gives the full planned counts, and leaves the ratio null.
With no completed rank, the aligned count is also null. A step counts toward `steps_tokens_equal`
only after all ranks match. The short reason identifies the exception category. The local detail
contains the exception text. Materialization skips that interrupted epoch.

On the configuration's node, `session.sh` runs the phases `PHASES` names (`cpu build ties checkpoint plain settings record close
replay figures`; unset, all but `cpu`), each in its own process and time box (`TIMEOUTS`), ending at the first that fails, over `WORK`, a directory
kept between jobs: the two builds (the canonical selectors and the plain arm's top-k) by their sources' digest and
card, reused while their manifest and library match and rebuilt saying why where not; the checkpoint by configuration,
reused while it passes its check (a generated one is written by `checkpoint.py`, of its base fetching only config.json
and the tokenizer files); each job's record as `records/<job>/store`. A phase reads what an earlier job left, so one
job can run one phase (`RECORD` and `PLAIN` name the job whose record and plain rows it reads; default its own). Jobs side by side share
`WORK`: each serves on a free port, records under its own name, and makes a build or the checkpoint under a lock,
beside its place, then renames it there. Without `WORK` all of it is the job's and removed. Its header lists its
inputs; `OUT/summary.json` holds each phase's row with its workloads' or epochs', and what it left in `WORK`.

For a pinned Hub checkpoint, metadata and the config digest are checked before
any weights transfer. Up to eight downloads overlap with shard verification.
A failed check stops new downloads while in-flight transfers finish. An existing
snapshot is checked offline for missing files before hashing. Both paths require
every shard digest and a final config check.

Without `WORK` or an explicit `CHECKPOINT`, each Hub job exclusively creates a private
directory under `CHECKPOINT_STAGE` (default `/dev/shm`). The same user, configuration
and pinned manifest yield the same model path across sequential jobs. This keeps the
path component of vLLM's tuning key stable. If the name is occupied, the job uses a
random directory and leaves the existing entry untouched. The weights are still
fetched, verified and removed for each job. Generated models keep random staging paths.

## Try it

~~~sh
python -m pytest tests/benchmarks/serving
python -m pytest tests/adapters/vllm/test_e2e.py
~~~

Run the suites separately in the project environment. The first checks the benchmark and report.
The second exercises recording, close and replay with simulated vLLM on CPU.

## Replay timing

Each replay epoch retains its overall wall time and a breakdown in `timings`. Reopening and compiling the epoch
is `reclose_s`. Constructing the shared engine is `engine_init_s` on the first use only. `replay_and_align_s`
includes restore, execution, checking and trace capture, excluding the constructor. `materialize_s` contains
the selected blocks and may itself invoke the engine. File handling and cleanup can leave a residual.
Do not add these components to the overall time or combine them with HTTP serving latency.

## Analyze a published session on CPU

Run `python -m benchmarks.serving.report PATH_TO_SESSION_OUT --out report.json` from the repository root.
Offline analysis requires only Python 3.11+ and the checkout. No dataset installation or engine is needed.
This reads the phase documents without starting an engine. Exit 1 means no comparison qualified.
An excluded workload retains its raw observations and the reasons for exclusion.

The `startup` section counts each engine once. When its local vLLM log is available,
it reports the longest observed model load, graph capture and completed FP8 MoE tuning
event, plus the engine initialization timer. These intervals overlap. Do not sum them
or include them in warmed serving latency. Missing events are unknown. The FlashInfer
configuration digest identifies a tuning key. A matching key alone cannot establish a
cache hit. `flashinfer_configs_loaded_max` and `flashinfer_configs_saved_max` report
explicit load and save events for that key, taking the maximum across ranks. A load
does not prove coverage of every kernel. A missing count is unknown.
The [pinned implementation](https://github.com/vllm-project/vllm/blob/d9105ea8001e0a6d77a96327d17515bb5791fb36/vllm/model_executor/warmup/flashinfer_autotune_cache.py)
derives it from vLLM configuration, including the model path. Keep the same verified
snapshot at a stable path when comparing repeated launches.

The report also lists `repeat_issues` by arm and workload even if only stock results exist.
A change in ordered token IDs between repeated passes excludes the comparison, including when
both arms change in the same way. Shared-prefix repeats must reuse timed and warmup request
hashes. Isolated repeats salt the wire requests differently on each pass and still require
matched hashes between arms at each repeat. A single observation cannot establish repeatability.

For an experiment that requires a complete stock versus recording comparison, pass
`--require-paired` to `session.py job` and include the `figures` phase. When invoking
`benchmark.py figures` directly, pass `--require-paired WORKLOADS` with the original workload list.
This checks the declared engine plan against the requested series and requires a qualified
pair for every occurrence of every workload. Repeat each shape at least twice. The result
includes `recording_pairs` only for qualified series. A missing shape, token mismatch or
excluded series fails the phase. Without this option, figures remain diagnostic and a
successful exit alone says nothing about token equality. Replay coverage, settings
comparisons and circuit precheck remain independent.

To isolate the incremental cost of recording, use `--phases "build ties checkpoint settings record figures"`
with `--require-recorder-pairs`. This loads two engines sequentially on one staged checkpoint.
For archived phases, use `benchmark.py figures --settings SETTINGS_JSON --store STORE --out OUT
--require-recorder-pairs WORKLOADS`. The settings and recording arms must have identical declared
launch arguments and environment, complete warmed trials and matching ordered token IDs.
The `record_over_settings` fields use settings as the denominator. They cannot establish
total overhead against optimized stock. With all three arms, pass both strict flags to require
both comparisons. Stock drift still fails `--require-paired` even if recorder pairs qualify.

Before engine startup each arm publishes the planned workload names in execution order, grouped by engine.
A report requires all planned rows on the declared engines, even when two interrupted runs have identical
successful prefixes. Archives without a plan retain raw observations and an independent
`published_epochs_complete` check on the available replay evidence. They cannot establish coverage
of the intended run or qualify for serving estimates.

When strict figures fails after both arms completed in the same job, the session checks the
original trial rows for an actionable cause. The phase reason distinguishes incomplete pairs,
missing request digests, failed stock or recording repeats, unmatched trials and different
output IDs. A generic failure remains generic if the rows do not establish a mismatch.
This diagnostic runs only on the failure path and cannot qualify a comparison.

For each workload the report pairs repeats by occurrence within each arm. It requires a clean common revision,
configuration, seed and engine sizes. Each arm checks the installed vLLM commit, pinned libraries and
checkpoint config before startup. The report requires matching GPU inventories and drivers, ordered request
hashes for warmup and measurement, matching prior workloads on each server, the same dataset, per-request token ID
digests and at least two complete pairs. A failed or mismatched repeat excludes that comparison. Medians are
over paired ratios. A throughput ratio of 0.8 means 20% less throughput and 25% more time per token.
`record_over_plain` measures the combined serving cost. `settings_over_plain` measures the settings and pins.
`record_over_settings` measures the incremental recorder cost. Percentages do not add.

Older runs missing these fields remain available as raw observations. The inventory covers the host or lease.
Server launch arguments and environment overrides describe requested settings. They do not attest worker
placement, resolved engine defaults or the contents of the weight shards. The plain arm uses the same capacity limits. Establish how this baseline compares with the fastest stable
stock configuration before describing the result as overhead against optimized defaults. Startup times can
repeat across rows sharing an engine. The report keeps warmup and boundary close outside measured serving,
and reports offline close, replay and circuit precheck separately. A successful serving comparison alone
establishes neither exact replay nor the cost of proof generation.

### Streaming latency

Use `--response-mode stream` in each serving phase, the session job or the interleaved benchmark.
The shell accepts `SERVING_RESPONSE_MODE=stream`. Full responses remain the default. The mode
is part of provenance. The request digest includes the actual stream flags and usage option.

| Interface | Responsibility |
|---|---|
| [ServingTrial](protocol.py) | Carry the same request, timing and cache policy into each arm. |
| [Traffic](traffic.py) | Construct timed and warmup batches with the same wire fingerprints in preview and execution. |
| [Transport.post](client.py) | Submit one body. The client owns scheduling, timestamps, validation and aggregation. |
| [Loopback](transport.py) | Reuse HTTP/1.1 connections within one server lifetime, with one request in flight per connection. |
| [completion](streaming.py) | Decode the pinned vLLM single-choice completions stream. Normalize token IDs for the same post-pass digest as full responses. |
| [bind and verify](emissions.py) | Match HTTP completions to local prompts and audit the posted outputs against replay. |
| [evidence](evidence.py) | Share output pairing and rank-by-rank checks between live guards and offline review. |
| [report](report.py) | Qualify paired repeats and report serving metrics independently of replay coverage. |

The [pinned server](https://github.com/vllm-project/vllm/blob/d9105ea8001e0a6d77a96327d17515bb5791fb36/vllm/entrypoints/openai/completion/serving.py)
sends one JSON object per data line. The client requires generated IDs, a successful finish, final
usage with the matching token count, and the terminal marker. It ignores prompt IDs and heartbeats.
No text reconstruction is used.

The local transport uses the same pool for warmup and timed passes on one engine. A new engine
gets a fresh pool. Responses are drained before reuse, including the final chunk of an SSE stream.
A failed POST ends that request without retry or redirect. The transport identifier is recorded in
provenance so a pooled run cannot qualify against a legacy per-request connection run.

- `ttft_p95_s` measures time to the first generated ID observed by the client. Paced trials include
  dispatch lag. Unpaced trials start at dispatch.
- `tpot_p95_s` is the p95 over per-request (last ID time − first ID time) / (generated tokens − 1).
  `tpot_requests` counts eligible multi-token requests. A single burst has zero observed decode
  duration. No ratio is formed against zero. A median ratio requires a defined ratio in every pair.
- `max_chunk_gap_s` measures the longest gap between token-bearing chunks within a request.
  `token_chunks` counts those chunks across the pass. A speculative burst has one arrival time.
  These are client observations, with no visibility into token spacing inside a chunk.

For a quick CPU contract check run `python -m pytest tests/benchmarks/serving/test_streaming.py`.
The fixture exercises a local HTTP server. Live endpoint compatibility and sustained capacity require
separate measurements.

### Offered load

The default keeps up to the selected concurrency busy. For a paced trial, use a positive
`--rate` in requests per second and a `--timing-seed` on every serving phase or session job.
The interleaved benchmark also requires `--timing rate`. The session shell accepts
`SERVING_RATE`, `SERVING_TIMING_SEED` and `SERVING_PREFIX_POLICY`. No traffic distribution
is assumed to represent production. Choose the rate independently of the arm.

The shared dataset generator samples exponential gaps, including the first gap. Both the warmup
and measured passes follow the same arrival offsets with different prompt seeds. Request hashes
include the schedule. A concurrency cap queues excess requests in the client. In this mode
latency starts at scheduled arrival and ends after the response is parsed. Compare
`dispatch_lag_p90_s` and `dispatch_lag_max_s` with `http_p90_s` to detect client backlog.
Quantiles of the two components need not sum to the end-to-end quantile.

Wall time includes idle gaps and draining after `last_arrival_s`. The paced report labels
`delivered_throughput_ratio` separately and omits extra time per token. In the interleaved
benchmark and figures, throughput likewise describes delivery at this offered load. Use the
unpaced experiment for saturated throughput, after checking the client and concurrency permit it.

### Fixed observation window

For scheduled streaming trials, `--window 10:70` measures client delivery from 10 seconds
inclusive to 70 seconds exclusive after each pass starts. Set `SERVING_WINDOW` for the shell.
Choose the interval **before** collecting results. There must be arrivals inside it and the
schedule must continue through its end. Check these conditions before engine startup.
The default leaves whole-pass measurements unchanged.

| Statistic | Population |
|---|---|
| `window_tokens_per_s` | All generated IDs arriving inside the interval divided by its duration. A burst is counted at its observed time. Includes deliveries from earlier requests. |
| `window_ttft_p95_s`, `window_tpot_p95_s` | Requests scheduled inside the interval, including ones finishing during drain. |
| `window_arrivals`, `window_completed` | Scheduled arrivals and HTTP completions occurring inside the interval, respectively. |
| `window_outstanding_start`, `window_outstanding_end` | Scheduled requests awaiting completion at either edge, including client backlog. |
| `window_dispatch_lag_max_s` | Largest dispatch delay for a request scheduled inside the interval. |
| `window_carry_dispatch_lag_max_s` | Largest full dispatch delay among earlier arrivals still queued at the opening edge. Zero for an empty opening queue. |

The paired report adds `window_delivery_ratio` when the baseline delivered tokens. A full
response is still validated even if all its tokens arrive outside the interval. The interleaved
driver retains interval metrics in `parts.json`. Its standard ratios continue to describe the
whole pass. Interval metrics alone do not certify sustainability. Check backlog across repeated
intervals, stock drift, dispatch lag and server queue depth before interpreting capacity.

### Synthetic mixed traffic

Use [glm53_mixed_synthetic](../../library/datasets/definitions/glm53_mixed_synthetic.toml)
with split `calibration` for stock tuning and `evaluation` for held-out checks. For example,
`glm53_mixed_synthetic:evaluation@32` schedules 64 requests with at most 32 active HTTP workers.
Repeat the workload in the list for repeated measurements. Each split shuffles 32 short,
24 shared-context and 8 long requests. Four groups of six share 1,536 prompt tokens.
Unique suffixes keep recorder matching unambiguous. Named datasets repeat their prompts
during warmup. Use `--prefix-policy isolated` to prevent whole-prompt reuse across passes
while preserving sharing within each pass. Reserve shared mode for an intentional hot-cache test.
Isolated repeats must have identical timed and warmup request hashes before isolation,
including tenant partitions and scheduled arrivals. Each pass must have its own wire hash,
matched across arms. Older isolated archives without both pre-isolation hashes cannot
establish repeat identity under this check.

These are synthetic lengths and frequencies. The requests have independent random token IDs
outside shared prefixes and fixed greedy output budgets. They do not reproduce text semantics,
multi-turn dependencies, cancellation or real user traffic. Calibrate against an approved
trace before interpreting results as production overhead. Check the scheduled horizon and
window sample size at each rate. A short fixture cannot establish sustained capacity.

The client checks the number of choices and each choice's length after timing. When
`ignore_eos` is true and no explicit stop conditions apply, every choice must deliver
exactly `max_tokens`. Equal totals across requests cannot compensate for truncation.

### Diagnose differences between servers

Use `--server-metrics on` (session shell `SERVING_SERVER_METRICS=on`) on all serving
phases for a diagnostic trial. This opts into the pinned vLLM server's prompt token
details and per-request metrics. The default is off. Keep diagnostic runs separate
from the primary timing experiment. Collecting metrics and transmitting them can
alter performance. The client aggregates them after the pass, without extra polling.

The [telemetry reader](telemetry.py) handles both full responses and final stream usage
events. `server_queue_p95_s` measures time queued before scheduling. The pinned
[server implementation](https://github.com/vllm-project/vllm/blob/d9105ea8001e0a6d77a96327d17515bb5791fb36/vllm/entrypoints/generate/base/serving.py)
starts its first-token clock at scheduling. We call this `server_scheduled_to_first_token_p95_s`.
Use client TTFT for the latency objective. Percentiles of components do not add.

Cache reuse and draft acceptance divide summed token counts. Draft statistics are
optional even with timing enabled. Each signal has its own request count. Missing
observations suppress its aggregate and paired delta. Zero reported hits and missing
coverage are distinct. Window metrics use the scheduled arrival cohort through drain.
The paired report subtracts stock from the candidate, with fraction differences on
a 0–1 scale. Unequal prompt counts invalidate a fully observed pair. A change in
cache reuse or drafting is a potential explanation for timing changes.

### Screen one offered load

Pass `--limits limits.json` to the offline report with positive limits in
seconds. Set `ttft_s` and `tpot_s` from the service objectives and `dispatch_s` from the
load generator's permitted scheduling error. Optionally set `max_chunk_gap_s` to bound the
longest pause between token-bearing events for any request scheduled in the window, including
its drain. A single burst has zero gap. A long pause can violate this limit even when the
request's mean decode interval is small. This measures client-visible delivery and includes
network and client effects. Missing gap evidence is inconclusive when the limit is enabled.

Freeze these limits before comparing arms.
The same thresholds apply to stock and recording. Without a file the report remains descriptive.

- `window_waiting_start` and `window_waiting_end` count requests due but still waiting for a
  client worker. `window_dispatched` counts HTTP calls started in the interval. Outstanding
  minus waiting gives requests inside the transport at each edge.
- `window_mean_waiting` and `window_mean_in_flight` integrate time spent in the client queue
  and inside the transport respectively. In-flight time includes networking and parsing.
  Only server telemetry can attribute that time to engine work.
- A screening result requires exact paired outputs, verified replay and three or more
  matched warm windows. Excessive dispatch lag (including the opening queue), a growing
  client queue, missing measurements or absent multi-token traffic make the result
  inconclusive. Growth in requests already dispatched blocks a pass, even if a shrinking
  client queue hides that growth. With valid dispatch and complete evidence, a p95 miss
  still counts as a service limit violation when in-flight requests increase. It does
  not identify the engine as the cause. All trials and misses stay visible.

With limits, exit 0 requires both arms within limits on all compared workloads. Exit 1
includes insufficient evidence and measured misses. Read `offered_load` for the reasons.
A passing point is a candidate for a subsequent capacity sweep. Random fluctuations in
outstanding counts can make a short trial inconclusive. Use longer windows and server
telemetry to resolve them.

### Compare a grid of offered rates

Run `python -m benchmarks.serving.sweep SESSION_A SESSION_B ... --limits limits.json --out sweep.json`
from the checkout. Supply separate session directories at distinct rates, or [one shared-engine session](#several-offered-loads-per-warm-engine). The command rechecks
each archive, including recorded emissions. Keep the request list long enough to cover the
window even at the highest rate. Use the same clock seed, window, request bodies, warmups,
cache policy, builds, launch settings and hardware. Every rate must reproduce the same
ordered output IDs. A mismatch excludes the sweep. Older runs without separate body hashes
can still be inspected with the single-session report.

Each workload shows the highest passing **offered requests/s**, its observed median output
tokens/s and the first attributable latency miss for each arm. An inconclusive point stays
visible and cannot bound a pass. Exit 0 means every arm has a pass below a miss with no
conflicting observations. Exit 1 also covers missing bounds and nonmonotonic results.
Refine a bracket with an intermediate rate or investigate conflicting trials before proceeding.
These are tested points against the declared stock policy. Establish optimized stock separately.
No interpolation or sustained capacity ratio is implied.

Add `--target-rate-ratio 0.95` to plan the next paired test. This asks whether
the recording arm can sustain 95% of the stock **offered request rate** under
the same limits. The optional `refinement` field describes how much the spacing
of the tested rates leaves unresolved. It assumes that each arm has a single
threshold with passes below it and misses above it.

- Divide recording's highest pass by stock's first miss for the lower end.
  Divide recording's first miss by stock's highest pass for the upper end.
  This range accounts only for grid spacing. Sampling noise, the confidence
  interval and delivered tokens/s need separate analysis.
- When the range contains the target, `next_rps` bisects the wider relative
  gap using its geometric mean. If both arms passed 100 and missed 110
  requests/s, test both at about 104.88. An independent session adds a point.
  For shared engines, rehearse a new balanced grid including the new rate.
  Keep the old and new sessions separate.
- Missing brackets, conflicting results or inconclusive trials require
  investigation first. A range entirely above or below the target needs no
  finer grid for this question. The suggestion leaves the exit criteria
  unchanged and never starts a run.

### Warm engines and prefix reuse

The serving phases, session job and interleaved benchmark accept `--prefix-policy shared` (the default)
or `--prefix-policy isolated`. Both leave the engine's prefix caching settings unchanged.

* Shared lets identical prompts reuse blocks from earlier passes on that engine. Named datasets can issue
  the same prompts during warmup. Repeated generated workloads use the same measured seed each time.
* Isolated assigns a distinct vLLM `cache_salt` to warmup and each measured repeat. Requests within a pass
  can still share prefixes. The salt depends on workload name, occurrence, warmup and any existing partition.
  It is identical across arms even when recording groups workloads by boundary interval. Use this for a
  warmed engine with fresh traffic and repeatable tokens. It does not measure actual cache hits.

Keep results separate by policy. Compare like engine lifetimes and workload orders. A phase-batched
session amortizes engine startup while an interleaved control diagnoses drift. Neither a fresh engine
nor a new seed alone guarantees that timed requests have no prefix in common with warmup.

`replay_coverage` independently checks the recorded epoch list against close and replay, including per-step
rank rows, sampled ID verdicts and emitted counts against the measured output count. Close publishes
the compiler's expected launch counts by replay block, step and rank in `launch_plan`. Each row must
match, including steps with no emitted tokens. Close and replay must both identify the same posted
advice bytes by SHA-256. Missing and duplicate explicit epoch selections fail before replay. Empty
evidence, plans-only diagnostics and older captures without rank counts cannot establish coverage. This
field is independent of the stock comparison and of circuit precheck.

After close, the client matches each tokenized prompt to a local recorder request and checks the
entire emitted sequence against its HTTP token digest. Scheduler arrival order may differ from
submission order. Identical prompts with identical completions are interchangeable. Different
completions for the same prompt fail as ambiguous. The current check assumes one completion per
tokenized prompt. Only the request numbers in HTTP order (`recorded_requests`) and the separate
`verify_outputs_s` time are added to the row. Prompts stay local.

The report and interleaved guard recheck the posted emission files against those numbers, HTTP
digests and replay step counts. A closing request can leave an empty file in the prior epoch.
An extra nonempty sequence, an absent mapping or a changed token prevents verified coverage.
Offline checks rely on the prompt association established during recording.

A one-token request can wake the engine to close an epoch. The recorder opens the next epoch before
it schedules that request. Each recorded row lists these leading `boundary_tokens`. They count toward
replay coverage and stay outside the timed HTTP workload. `warmup_close_s` measures closing warmup
separately from warmup itself. Older published rows lack this split.

### Diagnose trace writing on one loaded engine

For a fresh private store, run the recording phase with repeated workloads, for example

```sh
python benchmarks/serving/benchmark.py record --configuration "$CONFIGURATION" \
  --checkpoint "$CHECKPOINT" --store "$STORE" --out "$OUT" \
  --hook-control --warmup --prefix-policy isolated --workloads 1x8x2,1x8x2
```

The same option on `session.py job` requires recording as the only serving arm.
Use one boundary interval and at least two repeats per workload. Close and replay
as usual. All inputs must be approved for recording, including the unrecorded
passes whose KV rows can survive into the first snapshot.

The engine first runs the entire workload plan with pins and allocation tracking
active but no trace. After all responses finish, it activates recording for the
next warmup. The first snapshot and warmup close finish before the timed pass.
Only the recorded trials enter close and replay.

In `record.json`, `hook_control` holds the earlier measurements and
`trace_over_hook_control` compares the later trials with the corresponding
controls. Check for issues per workload. All repeats must match ordered output
IDs and pre-isolation inputs, with distinct wire fingerprints. These fixed-order
ratios are diagnostic. They include time-order effects, exclude the installed
hooks' common cost and say nothing about replay correctness. The provenance flag
keeps this protocol separate from the independent stock and settings comparisons.

## Collect observations for offline diagnosis

For a short, separately authorized second-engine session, the optional `capture` phase takes a complete
recording store and checkpoint. It loads the plans, restores each replay block and requests all alignment
inputs. It writes only to a separate output directory. Use a new directory per attempt. The default
`replay` phase and node schedule remain unchanged.

~~~sh
python benchmarks/serving/benchmark.py capture --checkpoint DIR --store STORE --epochs 1,3 --out CAP
python benchmarks/serving/benchmark.py align --store POSTED --launches CAP/launches/1.jsonl --out CHECK/1
python benchmarks/serving/benchmark.py align --store POSTED --launches CAP/launches/3.jsonl --out CHECK/3
~~~

Use the measured epoch numbers in `record.json`. On CPU, POSTED can be the published subset of STORE.
A missing or oversized retained read fails capture and leaves the trace for diagnosis. A successful
`capture.json` only reports collection. Run alignment against every captured epoch to check signatures,
sources and emitted IDs. The optional `align --plans-only` also skips circuit emission. Neither collection
nor offline alignment materializes application values. Use ordinary close and replay for that evidence.

### Diagnosing three-arm output differences

When strict figures fail after all three arms completed, the session can report
`ids-` followed by one code per workload in first appearance order. Each comparison
uses ordered per-request token digests and checks repeats. The code describes output
equality only. It never overrides the failed verdict or establishes a cause.

| Code | Observation |
|---|---|
| same | All three agree |
| pins | Settings and recording agree, stock differs |
| record | Stock and settings agree, recording differs |
| revert | Stock and recording agree, settings differs |
| both | All three differ |
| drift + arm letters | Ordered output IDs changed between otherwise comparable repeats. Letters in order are s for stock, p for settings, r for recording. |
| short | Fewer than two repeats |
| missing | Missing or invalid request fingerprints |
| invalid | Failed repeats, inconsistent inputs within an arm, or incomplete output evidence |
| unpaired | Arms have different workloads, requests or counts |
| unstable | Older sessions combined all of these failure modes |

For example, `ids-driftsp-record` means stock and settings each varied across
repeats for the first workload. On the second, stock and settings agreed while
recording differed. The first workload says nothing about agreement between arms.
If inputs or token evidence are incomplete, the diagnostic withholds attribution.
Session reasons carry at most 40 characters and never include request or output hashes.

### Independent verification and timing outcomes

When both checks are needed, request `plain record close replay figures` after
setup with `--require-paired`. This order prevents stock output drift from
suppressing replay. If close or replay fails, the session still attempts the
requested CPU comparison on successful local plain and record phases. It skips
dependent work and retains the first failure and a nonzero job status. A valid
timing comparison alone cannot establish replay correctness. Keep figures first
when a failed comparison should stop the run before verification.

### Several offered loads per warm engine

Pass one positive rate per existing workload with `--rates` (`SERVING_RATES` in
the shell entry point). For example, use this fragment on the session job command
to interleave three repeats of two scheduled loads with one launch per arm.

~~~sh
--workloads 64x256x32,64x256x32,64x256x32,64x256x32,64x256x32,64x256x32 \
--rates 1,2,1,2,1,2 --response-mode stream --prefix-policy isolated \
--timing-seed 1 --window 5:25 --require-paired
~~~

The rate plan assigns a load to each pass in input order. Use a single boundary
interval to keep one engine per arm. The protocol still warms each pass and drains
it before the next. Every rate must cover the whole measurement window. Cache salts,
repeat indices and comparisons use the workload name including its `~rate` suffix.
The strict figures check binds the rate plan to the requested order. Use the full
phase report for this mode. A transport that only preserves unsuffixed shape names
cannot identify each load by name. For a single warm session, run the same sweep command with one directory.

~~~sh
python -m benchmarks.serving.sweep SESSION --limits limits.json --out sweep.json
~~~

Use one workload shape, a common timing seed, isolated cache namespaces and at least three
repeats at each of two or more rates. Every rate must have the same repeat count. The sweep
checks ordered output IDs and the timed and warmup content hashes before cache isolation
and scheduling. Wire hashes must remain distinct across the session. Exact replay, matching
arms and valid window measurements are still required. Old multi-rate sessions lacking these
content hashes retain per-rate reports only.

The report preserves the rate order. Alternate or counterbalance the order to expose drift.
Each point describes the measured session with pauses for warming and draining between passes.
A bracket does not establish saturation or production capacity.

### Testing the cost of graph padding

Three simultaneous requests verifying five drafts plus one target position each
need 18 positions. The default TP8 grid rounds 18 up to 24. The compiler charges
advice for inputs that padding rows read without a producer. Four requests use
all 24 positions and can therefore cost less to close.

The experimental profiles in [supported.toml](../../adapters/vllm/supported.toml)
extend the full-model grid for controlled comparisons.

| Configuration | Additional graph sizes | Intended comparison |
|---|---|---|
| `glm53-fp8-b300-tp8-mtp5-decode18` | 18 | Isolate the three-request case |
| `glm53-fp8-b300-tp8-mtp5-decode-through-10` | 18, 30, 36, 42, 54, 60 | Avoid padding when one to ten live requests each verify five drafts |

The second profile retains the existing graphs at 6, 12, 24 and 48 positions.
Mixed prefill and decode, partial draft rows and resumed requests can still
need padding. The added sizes can also change which graph handles a prefill.

Use each profile with `session.py job --configuration` and the same
workloads, arrival policy and warmups as the default run. The stock launcher
keeps its own graph policy. Report the profile separately and measure startup
again because additional graphs may affect initialization and memory. Client
concurrency alone cannot establish the number of active requests at any step.
Each fully planned epoch in `close.json` reports `padding`, including when
emission later exceeds the advice limit. A failure during planning has no such
summary. `scheduled` counts positions in request spans and `launched` counts
positions after graph padding. `extra` is their difference. `padded` groups
only steps with extra positions by the two counts. For example, three steps
launching 24 positions for 18 scheduled positions contribute 18 extra positions.
The offline report retains the four totals. The summary counts each step
once across ranks and includes control requests.
Placeholder drafts inside a span count as scheduled. These counts describe
the recorded schedule. They cannot by themselves establish the cost in advice
bits, the cause of a refusal or how another grid would change request order.
The advice limit and replay requirements are identical for both profiles.
