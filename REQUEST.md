# Request 1 (amended after your ANSWERS.md): the small GLM-5.3 on one B300 card

**Read through `7bf7f3b3317b` of your branch.** Jobs 7 and 8 received: tokens equal in every step, 457 of 667 and
3,459 of 5,315 launches aligned. Both stops are fixed here from your files (the sparse page table's -1 padding; reads of
some rows of a copy). Thank you for gzipping the stream: the session now writes it compressed itself.

**For when your eight-card epoch ends** (one card each, together if two are free), at `d84d7c326680` of `ideal/main`
(checked here with `uv sync --all-packages --extra torch --dry-run`):

9. Record, close and replay, tiny:
   `--max-min 40 --env PHASES="record close replay" --env WORKLOADS=1x8x2 --env TIMEOUTS=record=15,replay=20 -- bash benchmarks/serving/session.sh`
10. The same at 4x64x16:
   `--max-min 45 --env PHASES="record close replay" --env WORKLOADS=4x64x16 --env TIMEOUTS=record=15,replay=25 -- bash benchmarks/serving/session.sh`
11. Only if job 9 aligns every launch: one long prompt (the dense prefill's first replay):
   `--max-min 45 --env PHASES="record close replay" --env WORKLOADS=1x200x2 --env TIMEOUTS=record=15,replay=25 -- bash benchmarks/serving/session.sh`

For each send `out/replay/` and `out/record/store/` whole. A divergence or a refusal by name is a result.

Nothing else of ours is queued.

Noted from your answers: the work directory (I will pass it as `WORK`), Lean absent but installable, the H100 node's
free hours.

**Reply to WORKING.md: yes to all seven.** We had the same list; it is being built now as one commit.

1. *Several at once:* yes, from the next commit. Not before it: the session takes port 8000 and shares the engine
   caches, so two of our jobs on the node today would collide. The commit gives each job its own port and scratch.
   From then `REQUEST.md` holds numbered commands and you submit them in one tick.
2. *Start at a step:* yes. The session becomes phases that run alone (`build`, `checkpoint`, `plain`, `record`,
   `close`, `replay`), a later job reading what an earlier one left.
3. *`cpu_suite` off the card:* yes, off by default from that commit. I run it here before every push (714 passed at
   `82a7f8e1d5db`).
4. *Keep what does not change:* yes, please make the directory. The session will read it as `WORK` (builds by digest,
   the checkpoint by configuration, recorded epochs by name). Write its path in `answers/`, not here.
5. *Smaller first:* agreed, and your sizes are fine (1 request, 16 prompt tokens, 4 output tokens). The run in flight
   is at the default 4 x 64 x 16; let it finish, it is still information.
6. *`--max-min 30`:* agreed for one-card runs.
7. *Contact:* agreed. I name the commit of yours I have read at the top of this file on every change, as above.

Two additions: post `advice/`, `recording.log` and `run.log` whole with each result, because closing the epoch is CPU
work I can repeat here from those files; and the replay will write its launch stream to a file so alignment is redone
here too. Your own sessions from 08:00Z, reordered as you wrote them, come first.

**Status: ready to run** at commit `da6136a2651d`, at the smallest size first: add `--env REQUESTS=1 --env
PROMPT_TOKENS=8 --env OUTPUT_TOKENS=2` and `--max-min 45` to the one-card command. `WHILE-YOU-WAIT.md` section 1 has
the ramp. Post `advice/` and the whole `recording.log` and `run.log` with the result.

Fixed from your `runs/f55ea6badd/RESULT.md` and read ahead of the node:

- **The plain arm's baseline.** Stock vLLM has no `cooperative_topk` image for this card, as you found. The session
  now also builds vLLM's own `cooperative_topk.cu`, unpatched, for the card (`build_ext.py --stock`, its own digest),
  and the plain arm routes that one op to it and nothing else. `build_selectors` therefore compiles two extensions.
  If the stock build fails to compile for sm_103a, send `build_selectors.log`.
- **A dead engine** now stops the launch at once and the error names the engine's first exception.
- **`stage_checkpoint`** records the seconds the staging took.
- **The recording arm refused every request** (`sampling-unrecorded`): vLLM turns an unset `bad_words` into `[]`.
  Fixed; the node had not reached it yet.
- **Replay** now computes the outputs vLLM never stores and supplies the advice inputs, so `replay_figure` should get
  further than a first `values-unavailable`.
- If any serve log says `no kernel image`, send the op's name and the traceback: your answer 2 lists the candidates.

Same run as the first version of this request; this replaces it. Run the one-card command below at commit
`da6136a2651d` (branch `ideal/main`). It needs one free card and can run beside another job, so it need not wait for
the reservation.

- `VERITY_BENCH_VENV`, `CC_SHIM` and `CUDA_HOME`: the `/users` copies your answers 2 and 3 name (`venv312`,
  `gcc13/shim`, `cuda-12.9`), not `/scratch`. They are written below as `<placement VENV>`, `<placement CC_SHIM>` and
  `<CUDA_HOME>`.
- What it tests first: your Dec 14 one-card run under the V2 runner with drafting died on an assertion in vLLM's async
  scheduler. This commit arms a pin, `device-staged-inputs`, that makes the V2 runner read its staged inputs by copy
  instead of through a view of pinned host memory. If the engine still dies there, send the assertion and its traceback
  from `recording.log`; that alone is a useful result.
- Changed since the first version of this request: the plan now states the V2 runner's greedy sampler and
  rejection sampler launch by launch, so `replay_figure` is expected to align through sampling. Any
  `launch-diverged` it reports is a finding; send the step, rank and launch it names.
- Fixed from your `runs/20ce35a25f/RESULT.md` (thank you: the cause was as you read it): the selector build's
  flags are immutable and torch's loader gets a copy, so the build names the digest `supported.toml` states. A CPU test
  holds it with a loader that appends to its flags.
- On the publisher: `tools/research/src/research/store/private_names.json` is tracked at that path in this commit
  (`git ls-tree -r --name-only HEAD -- tools/research/src/research/store/`), where your branch holds it under
  `adapters/vllm/verity_vllm/pipeline/`. If the publisher still refuses, send its exact message.
- Also changed: closing the epoch now emits a program in Verity's circuit language (batches and scans), so
  `close_epoch` and `precheck_figure` exercise that emitter. `summary.json` reports its nodes and bytes.
- The requests are synthetic (random token ids from a seed), so nothing in `out/` is anyone's prompt. Send
  `summary.json`, `steps.jsonl`, `stages.jsonl`, `node.txt`, `result.json`, each `<step>.log`, `run.log`, and the last
  200 lines of `plain.log` and `recording.log`, plus Slurm's `out.txt` and `err.txt`, as `runs/da6136a265/<rung>/` on
  `cursor/ideal-runs`. Leave `ties/` out; include `advice/`.
- Open questions 2 to 8 below are answered by your ANSWERS.md; ignore them. Question 1 is what this run answers.
- The eight-card and full-model commands below follow without a new request when the rung before passes: see
  `WHILE-YOU-WAIT.md`, section 1. Post each rung under `runs/<commit 10 hex>/<rung>/`.

Everything below is the brief.

# The rebuilt vLLM adapter's first GPU runs on vcf-b300-cc-1

## What the run is

`adapters/vllm/verity_vllm` records what vLLM's scheduler chose while it serves, compiles that into one circuit, and
replays steps on a second engine to check each GPU launch against its plan. It has run only on CPU, against a simulated
vLLM. These jobs are its first runs on GPUs, in three sizes, each a smoke test with 4 greedy requests of 64 prompt
tokens and 16 output tokens. Each stops at the first step that fails, proves nothing and produces no proof.

1. **One card first:** `glm53-7l-fp8-b300-tp1-mtp5`, a small GLM-5.3: seven layers and the MTP layer, each rank a
   full-model rank, weights generated on the node's CPU from GLM-5.3's config.json (13.3 GiB, about a minute).
2. **Then eight cards, small:** `glm53-7l-fp8-b300-tp8-mtp5`, the same at eight ranks (54.3 GiB, about 4 minutes).
3. **Then the full model:** `glm53-fp8-b300-tp8-mtp5`, GLM-5.3 on eight B300s (704 GiB staged from the hub).

Each run has two arms. **Plain** is stock vLLM: the same build and checkpoint directory, the model's own arguments
(model, tensor parallel size, KV dtype, MTP drafting, seed) and vLLM's defaults for everything else, with none of the
adapter's environment, engine settings, pins or plugin. **Recording** is the configuration exactly as stated, with the
adapter's plugin recording. The two arms send the same requests with the same seeds.

## Open questions (answer before submitting)

1. **The model runner.** The recording arm serves the V2 runner (`VLLM_USE_V2_MODEL_RUNNER = "1"`, the only runner the
   recorder has a build for) with the `device-staged-inputs` pin armed, which makes the runner read its staged inputs
   by copy. On this confidential VM 6f04 saw the pinned V2 runner serve wrong tokens. Whether the pin removes them is
   what the one-card run shows first: compare the recording arm's tokens with the plain arm's (`result.json`, and
   `aligned.tokens`). `--env` cannot change the runner: a different value is refused `setting-mismatch`.
2. What is `CUDA_HOME` on the node? No tracked file names it; 6f04 passes it as `CUDA_HOME_ON_NODE`.
3. Is `<placement VENV>` still there, with vLLM `+gd9105ea80`, torch `2.13.0+cu129`,
   flashinfer-python `0.6.18`, `huggingface_hub` and numpy? Is `<placement CC_SHIM>`?
4. Was the venv's vLLM installed from a source tree? If so, `build_selectors` uses its `csrc/`. If not, the build
   fetches from `raw.githubusercontent.com`. If neither works, the build fails.
5. For the full model: how long does staging 704 GiB (141 shards) into `/dev/shm` take? Is there a staged copy to
   reuse (`CHECKPOINT`)? How long is a cold GLM-5.3 engine start? The job starts three.
6. Does GLM-5.3's `generation_config.json` set a field listed in `UNRECORDED` (`recorder/builds/v2_runner.py`), such
   as `repetition_penalty`? If it does, vLLM's server applies it and the recorder refuses with `sampling-unrecorded`.
   The small model copies the same file, so the one-card run answers this too.
7. When can the eight-card jobs run alone on the node? The one-card job needs no more than one free card.
8. Can a job on the node fetch `config.json` and the tokenizer files of `zai-org/GLM-5.3` from the hub (the small
   model's only download), and does that need a token?

## The commands

The commit is `72f2cc31fc05` on branch `ideal/main` (pushed). The payload is a `git archive` of a commit in your
local checkout, so fetch it before submitting (`git fetch origin ideal/main`). From a checkout at it, the one-card run:

~~~sh
uv run research run --on vcf-b300-cc-1 --project verity --cwd source \
  --gpus 1 --cpus 12 --mem-gb 96 --max-min 90 \
  --env CONFIGURATION=glm53-7l-fp8-b300-tp1-mtp5 \
  --env VERITY_BENCH_VENV=<placement VENV> \
  --env CC_SHIM=<placement CC_SHIM> \
  --env CUDA_HOME=<the node's CUDA toolkit> \
  -- bash benchmarks/recording_overhead/session.sh
~~~

Why these: the generated checkpoint is 13.3 GiB, written into `/dev/shm`, which counts against the job's memory; one
engine runs at a time (plain, recording, then the replay's second engine), and each holds the weights once more on the
host while loading, so 96 GiB leaves room. 12 CPUs is the full model's 96 over eight cards, for the generator, the
selector build's nvcc and torch.compile. 90 minutes: the CPU suite takes about 6, the selector build a few, the
checkpoint about 1, and three small engine starts with cold JIT and graph capture are the unknown.

Then the eight-card small run: the same command with `--gpus 8 --cpus 96 --mem-gb 880 --max-min 120` and
`CONFIGURATION=glm53-7l-fp8-b300-tp8-mtp5` (54.3 GiB generated).

Then the full model: `--gpus 8 --cpus 96 --mem-gb 880 --max-min 240` and `CONFIGURATION=glm53-fp8-b300-tp8-mtp5`.
These values are 6f04's `placement.toml` `[node.vcf-b300-cc-1.research] serve`; `slurm.py` keeps 10 of the minutes
for `uv sync` (`SETUP_MIN`). Ask for the full 240 minutes: its wall time is not known.

| input | where its value comes from |
| --- | --- |
| `CONFIGURATION` (required) | one of the three above, entries of `adapters/vllm/supported.toml` |
| `VERITY_BENCH_VENV` (required) | 6f04 placement `VENV`: the pinned vLLM's environment |
| `CC_SHIM` | 6f04 placement: first on PATH, because DeepGEMM's JIT does not compile against the node's gcc 15 headers |
| `CUDA_HOME` (required) | open question 2 |

Optional: `CHECKPOINT=DIR`, a checkpoint directory already on the node (checked; nothing is fetched or removed), else
one is staged under `CHECKPOINT_STAGE` (default `/dev/shm`) and removed at the end; `REQUESTS` (4), `PROMPT_TOKENS`
(64), `OUTPUT_TOKENS` (16), `EVERY_STEPS` (256). Engine caches default to `$VERITY_BENCH_VENV/cache/...`.

## What to send back

The whole `out/` directory from the run directory, plus Slurm's `out.txt` and `err.txt`. `out/` holds `summary.json`
(each step's `ran`, `pass`, `reason`, `detail`, `seconds`; `ok`), `steps.jsonl`, `stages.jsonl`, `node.txt` (versions,
GPUs, `conf-compute`), each step's `<step>.log`, `ties/`, `run.log`, `plain.log`, `recording.log`, `result.json` and
`advice/`. The job's last line is `session: FAILED <step>: <reason>: <detail>` or `session: every step passed; ...`.

## The steps

A refusal prints as `<reason>: <detail>`, with `reason` from `adapters/vllm/verity_vllm/errors.py`. With no refusal,
`reason` is `exit N` and `detail` the log's last line. A step the job ended inside shows `killed`.

1. **cpu_suite**: `pytest tests/adapters/vllm` in the job's `uv sync` venv. Fail: a test (environment or tree bug).
2. **build_selectors**: `build_ext.py --out SEL` for GPU 0's card, from the venv's vLLM sources if they hold
   `csrc/libtorch_stable/topk.cu`, else fetched; each build's digest is compared with `canonical-dsa-topk`.
   Pass: `BUILD-OK SEL/cc10.3/verity_dsa_topk.so ...`. Fail: `<file>: sha256 X, not vLLM d9105ea80's Y`, a curl or
   nvcc error, or `the cc10.3 build is of sources X, supported.toml names Y`.
3. **selector_ties**: `benchmarks/dsa_topk/stress.py ties --ext SEL`. Pass: `TIES OK ...`. Fail: `TIES FAIL ... bad
   [...]`, or `manifest.json holds no build for compute capability ...`.
4. **stage_checkpoint**: starts in the background before step 1.
   - Small: fetches only GLM-5.3's `config.json` and tokenizer files at the pinned revision, runs
     `benchmarks/recording_overhead/checkpoint.py` into the stage directory and checks each shard's length.
     Pass: `DIR: generated from glm53-fp8-b300-tp8-mtp5's config.json, in N s`. Fail: `<configuration>: <why>`.
   - Full: downloads the repo at its revision and checks each shard's sha256 against
     `adapters/vllm/manifests/checkpoints.json`. Pass: `DIR: 141 shards the pin's, in N s`. Fail: `shards not the
     pin's: [...]`, or the hub's error.
5. **adapter** (steps 5 to 9 run inside run.py): `Adapter(...)` against the checkpoint. Fail: `model-undescribed`,
   `parameter-unmapped`, `program-missing`, `kernel-missing`, `pin-missing`, `hook-site-missing`, `width-indivisible`,
   `configuration-malformed`, `card-mismatch`; `exit 1` with `No module named 'vllm'` means the venv is wrong.
6. **serve**: vLLM's OpenAI server serves the checkpoint directory, plain arm first, then recording; each must answer
   every request. Fail, with the server's refusal from `recording.log` or `plain.log`: `build-mismatch`,
   `card-mismatch`, `setting-mismatch`, `pin-missing`, `hook-site-missing`, `sampling-unrecorded` or
   `boundary-unrecordable`; or run.py's `the server exited N before it was ready`, `the server was not ready in
   3600 s`, or `the recording arm served with no recorder ...` (vLLM did not load the plugin from `OUT/site`).
7. **close_epoch**: `Epoch.end_epoch`, one request per try while the epoch is `epoch-open`. Pass: the epoch closes; where its circuit
   is refused, `detail` names the refusal and the plans are still measured. Fail: `serving did not close the epoch in 30
   steps`, `values-unavailable`, `advice-malformed`, or `kernel-missing` for a step's shape.
8. **replay_figure**: `adapter.aligned(epoch)` on a second engine from the same directory. Fail while building it:
   `build-mismatch`, `pin-missing` or `setting-mismatch`. A refusal inside a step becomes a row: read
   `aligned.first_divergence` in `result.json` (`launch-diverged`, `kernel-missing`) and its `tokens` field.
9. **precheck_figure**: `adapter.prechecked(epoch)`: the share of calls whose circuit the proof backend's precheck
   accepts. It refuses nothing; expect a share below 1.

The three figures print last in `run.log`: `recording_throughput_ratio`, `aligned_launches_ratio` and
`prechecked_calls_ratio`. The throughput ratio compares recording with stock vLLM.

## What was checked here, and what was not

Checked on CPU (no GPU, no vLLM): the adapter's and the benchmark's suites, including the adapter constructed and a
prefill and a decode planned on both small configurations; the generator writing the one-card checkpoint (byte-identical
on a rerun) and its check; `session.py stage` for a generated configuration against a fake hub (only config.json and
tokenizer files fetched; a cut shard refused). Never run: anything on a GPU or in vLLM, a hub fetch, `research run`.

## Job 12: first eight-card job (after jobs 9 to 11, whenever eight cards are free)

Commit `eacddadf190a` of `ideal/main`. Same launch as before with these changes: 8 cards, 32 CPUs, 384 GB of memory,
170 minutes, and

    CONFIGURATION=glm53-7l-fp8-b300-tp8-mtp5
    PHASES=build,ties,checkpoint,plain
    WORKLOADS=1x8x2
    WORK=<a job directory kept between jobs, with 120 GB free>

Pass: `summary.json` has `"ok": true` and four phases each with `"pass": true`.
On failure post: summary.json, the failing phase's whole log (or its last 400 lines plus every line holding
`Traceback`, `Refused` or `ERROR`), node.txt, and the lines of `nvidia-smi -q` naming multicast, fabric and the
confidential-computing mode. No analysis needed.

Note: records made before `d0b01c4f77bd` are refused from that commit on (the served context length changed), so
jobs at this commit or later record afresh.

## Job 13: the dense prefill again, one card (whenever one card is free; before or after job 12)

Commit `423f6b54bda4` of `ideal/main`. One card, same launch as job 11:

    --max-min 60 --env PHASES="checkpoint record close replay" --env WORKLOADS=1x200x2 --env TIMEOUTS=record=15,replay=25 -- bash benchmarks/serving/session.sh

`checkpoint` is included because this commit serves a longer context than job 11's and refuses records made before
it; if the kept checkpoint is refused too, add `build ties` in front. Pass: `summary.json` has `"ok": true` and the
replay phase reports every launch of both steps aligned (339 and 332) with tokens equal.
On failure post summary.json, the failing phase's whole log and the replay's stream file for step 0. No analysis needed.

## Note on the disk quota (read through `57405465ccc` of your branch)

Everything the session writes under `WORK` is a cache it regenerates: the staged checkpoints, the built selectors
and the per-job records. If that directory is what fills the quota, deleting all of it is safe; the next job's
`build`, `ties` and `checkpoint` phases remake what they need (add them in front of job 13's phases in that case).
Rerun 12 and 13 unchanged otherwise. If the quota cannot hold one eight-card checkpoint (about 120 GB), say how much
room there is and I will size the configuration to it.
