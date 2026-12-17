# The serve tax

What each change Verity makes to the serving engine costs on every token served, measured against stock compiled
vLLM at the integration's pin (d9105ea80) on the same node, workload and SLO, and the serving cost, one number with a
target. Each arm is one engine configuration of vLLM's own OpenAI server (`vllm.entrypoints.openai.api_server`), its
change installed as a vLLM general plugin over the arm it names as its parent (`serve_tax.ARMS`).

Not yet: the serving profiles do not replace the free-form path; the dashboard's line (`vllm/serving-cost-glm53`) is
still `two-stage` over `compiled` on `chat,long`.

## Pieces

| piece | what it is | where |
| --- | --- | --- |
| the runner | the arms, models, loads and clients; serves an arm's passes and reads the cost, the table and the switch | `serve_tax.py` |
| the node's job | holds the GPUs, serves the arms in lifetimes, then the replays, restores and epochs it is asked for | `run.sh` |
| the server's plugin | the step trace, served ids, record modes, boundary rows and history tables | `servetax_plugin.py` |
| the replay | one served pass again on an empty engine of the arm's settings, compared step by step | `replay.py` |
| the restore | a restore arm's boundary state at one edge put into a fresh engine, replayed to a later edge | `restore.py`, `boundary.py` |
| the rebuild | a fresh engine started from a host copy of the K/V pages and the step record alone | `rebuild.py` |
| the TP restore | the restore across ranks at tensor parallel > 1 | `tp_restore.py`, `tp_restore.sh` |
| the epoch | an epoch an arm recorded taken through the protocol's steps over the adapter's interface | `epoch.py` |
| the release front | a stand-in for the network attester's release side on the node | `release_front.py` |
| the prefix plan | the full-size table of the repeated-prefix row | `prefix_plan.py`, `prefix_plan.jsonl` |

An arm is data: its flags, environment, plugins and boundary commitment's object are in `serve_tax.ARMS`, and the
runner has no code for any one arm. The two-stage serve's launch line is stated there alone, as the `two-stage` arm,
so a serve and its measured cost can't differ in an engine setting. Before an arm's server starts, the runner loads
each of its plugins once in the server's environment and refuses the arm where one doesn't load.

## What varies

| arm | its change | parent |
|---|---|---|
| `compiled` | stock vLLM, its defaults: CUDA graphs, torch.compile where vLLM compiles, chunked prefill, prefix caching, async scheduling | — |
| `compiled-again` | nothing: stock in a second server lifetime, for what two starts of one engine differ by | `compiled` |
| `no-prefix-cache` | `--no-enable-prefix-caching` | `compiled` |
| `published` | the server as vLLM's recipe for the model starts it (`Model.published`): its flags, speculative decoding among them, the job's context limit or the recipe's, and vLLM's own limit on requests at once | `compiled` |
| `eager` | `--enforce-eager` | `compiled` |
| `bi-compiled` | `VLLM_BATCH_INVARIANT=1`: vLLM's batch-invariant kernels | `compiled` |
| `bi-eager` | `VLLM_BATCH_INVARIANT=1`, eager: the committing path's execution, nothing committed | `eager` |
| `record` | the scheduler's step trace (`verity_vllm.engine.step_trace.StepTrace`), written by a thread of its own | `compiled` |
| `tick` | admission on the certified tick (`verity_vllm.pipeline.scheme_plugin`), τ calibrated on `record` | `record` |
| `tokens` | each window's tokens, 4 bytes each, committed in `rows-sha512` rows off the engine loop | `tick` |
| `tokens-only` | each Commit period's tokens committed as `tokens` commits them, without the tick | `record` |
| `boundary` | the boundary commitment at each replay block's edge: drained, the KV pool hashed by the row-table kernels and copied to host, the scheduler's state and each rank's runner rows and generators kept | `tokens-only` |
| `boundary-rows` | the two-stage audit's boundary commitment, prefix cache on: each window's finished requests committed by size class off the engine loop (`verity_vllm.pipeline.boundary_rows`) | `record` |
| `canonical-topk` | the canonical DSA top-k: `benchmarks/dsa_topk`'s plugin with `VERITY_DSA_TOPK=canonical`, its counters kept on the node | `compiled` |
| `two-stage` | the two-stage serve's launch line: `boundary-rows` with the canonical top-k and one attention layer's history tables (`serve_tax.TABLES`), prefix caching off, which the tables need | `boundary-rows` |
| `two-stage-tick` | `two-stage` admitting on the certified tick, served by the corpus's client | `two-stage` |
| `tick-certifier` | `tick` with the network attester itself in front, under vLLM's client (two commands) | `tick` |
| `prod` | nothing: `published`'s server, the stock arm the arms made from it are costed over | `published` |
| `prod-again` | nothing: `prod` in a second server lifetime, the noise floor of a cost over `prod` | `prod` |
| `prod-record` | the step trace, each request's prompt and served ids (`servetax_plugin.ServedIds`), and the canonical DSA top-k, which a replay of a pass sent by vLLM's client runs under and is compared with | `prod` |
| `prod-carried` | a window edge every `CUT_EVERY_STEPS` scheduler steps (256) or `CUT_EVERY_S` seconds: every running request cut (`verity_vllm.pipeline.cut_plugin`) and what the window wrote of the carried pool copied out (`pipeline.carried_pool`), each rank's share under `POOL_SHARD=1`; the plugins and environment the replays of an epoch's blocks run under (`epoch.SECOND`) | `prod-record` |
| `prod-topk-kv-writes` | the canonical DSA top-k and the DSA attention's KV writes kept in its captured graphs (`verity_vllm.engine.captured_kv_writes`), a sampled pass's client sending each user's seed: `prod-epoch` less the record, which `prod-epoch`'s cost is read over | `prod` |
| `prod-epoch` | an epoch's record (`verity_vllm.pipeline.epoch_plugin`), read back by the adapter's interface (`verity_vllm.adapter`): the advice written by a thread of its own, and a boundary every `CUT_EVERY_S` seconds (600) or `CUT_EVERY_STEPS` steps, where every running request is cut and what the steps since the last wrote of the K/V cache is copied out; closed after the passes | `prod-topk-kv-writes` |
| `prod-epoch-no-mtp` | `prod-epoch` with the recipe's speculative decoding off: an epoch whose steps run no draft pass and no rejection sampler | `prod-epoch` |
| `prod-seeded` | nothing on the server: `prod`, a sampled pass's client sending each user's seed as `prod-record`'s does | `prod` |
| `prod-trace` | the step trace and each request's ids: `prod-record` with the canonical top-k off | `prod` |
| `prod-all-on` | admission on the certified tick fed by a stand-in release front, and the edge snapshot, every rank's KV cache hashed and copied; useful-work kernels and commitment of values off | `prod-record` |
| `prod-tick` | `prod-all-on`'s tick with nothing recorded and no edge, its client sending each user's seed | `prod` |
| `restore-base` | seeded sampling, each sampled token's logprob returned | `record` |
| `restore-pause` | a replay block's boundary state taken and kept at each edge: drained, the KV pool copied to host and hashed, the scheduler's, block pool's, runner's and generators' state captured | `restore-base` |
| `restore` | `restore-pause` with every leaf of the engine core's state dumped at each edge and each step's GPU busy time timed | `restore-base` |
| `restore-unseeded` | `restore` with requests that carry no seed | `restore` |

The models (`serve_tax.MODELS`, `MODEL_ID`): `moonlight` (the default, one GPU), `glm53` (GLM-5.3 at TP8),
`glm53-standin` (the adapter's stand-in, `verity_vllm.engine.profiles.stand_in`: 7 layers, 16 routed experts, the 8
heads one card holds at TP8, GLM-5.3's hidden size, vocabulary, indexer, cache layout, MTP layer and FP8 blocks, from
random weights with GLM-5.3's tokenizer, on one card), `glm53-standin-tp2` (two cards, 16 heads: what only several
ranks show), `glm53-standin-tp8` (eight cards, 64 heads: GLM-5.3's collectives), and `llama8b`, `qwen3-30b` and
`llama32-1b` from pinned snapshots under `HF_HOME`. `run.sh` writes a stand-in's checkpoint under `/tmp`
(`serve_tax.py standin`, its tokenizer from `TOKENIZER_FROM`). A stand-in run writes no measurement into
`result.json`: what transfers to GLM-5.3 is per call and per step (a top-k call, the step record, the ids, the seeds,
the tick's admission, the snapshot's pause, and that they run together with MTP, the FP8 cache and the prefix cache),
not its serving time, its top-k slow-path rate, or what only eight cards have.

`published` is stock under the settings vLLM's recipe publishes for the model (`recipes/models/` in vLLM's repository)
on the runner's cards: the recipe's flags (`Model.published`) and its context limit where the job names none
(`Model.published_context`); a model with no recipe is refused. GLM-5.3's is "FP8 on 8xH200 (standard)": an FP8 KV
cache, five MTP draft tokens a step, and the tool-call and reasoning parsers. It departs from that command in two
things: the Python front end with `--tokenizer-mode auto`, since the pin has no Rust front end
(`PUBLISHED_FRONTEND=rust` asks for it on a build that has; `meta.json`'s `front_end` names it), and a context limit
of 262,144 tokens, the recipe builder's for these cards, since the model's own does not fit. `MAX_MODEL_LEN` sets
every arm's limit (`auto`: the longest the KV cache holds, resolved by the engine). `PUBLISHED_ARGS=--FLAG=VALUE,...`
adds what the recipe leaves to the operator, each flag once. The arm keeps prefix caching on, as a server has it, and
every pass starts from an empty cache.

Where `prod`'s server and requests differ from the recipe's line: every arm's `--seed 0` and
`--disable-uvicorn-access-log` (`serve_tax.BASE_ARGS`), and requests on `/v1/completions` with token ids, each
decoding to its recorded length, greedy or under `SAMPLED=1` at temperature 1.0 and top-p 0.95, naming its `user`,
so every arm serves the same number of tokens.

A new arm supplies: its parent, its flags, environment and plugins, in `serve_tax.ARMS`.
Fixed for every arm: the pin, the loads and the client of its job, and what an arm keeps that holds values, which
goes to `PRIVATE/<arm>` (`--private DIR`, outside every run's directory) and never under the published run directory.

## Interfaces

- From the workload: a load (`serve_tax.LOADS`) of a pinned dataset (`serve_tax.Dataset`, by SHA-512, from the
  serving profiles' file `benchmarks/production.toml`, fetched before any GPU is held by `serve_tax.py passes
  --fetch`), or the trace corpus (`benchmarks/network_e2e/traces`) under Poisson arrivals, or a plan
  (`PLAN_FILE`, the replay ladder's `benchmarks/replay_ladder/prod_plan.py`).
- From the configuration: `run.sh`'s header names every parameter (the model, arms, loads, reps, lifetimes, the
  Commit period, the replays, restores and epochs).
- It gives: the serving cost (`serving_cost.{txt,json}`, the run's `result.json`), the table (`table.{md,json}`),
  each replay's, restore's and epoch's record, and to `benchmarks/prod_repro` each arm's passes by side of a switch.

### The serving cost

One number: how much more GPU time an arm needs than stock to serve the same tokens, in percent of stock's serving
compute, with the loads sent by vLLM's own client (`vllm bench serve` at the pin). `verity bench serve_tax` is
`run.sh`.

- **A load.** `chat` is ShareGPT's first turns, 200 prompts, each decoding its recorded answer's length; `long` the
  client's synthetic dataset at 8,192 tokens in and 128 out, its goodput counting the time per output token alone;
  `prefix` has the row under the number (below). `PASS_PROMPTS=chat=N` makes a pass send N prompts at every rung,
  `chat=Kx` K prompts for each request the rung holds in flight. `serve_tax.py dataset chat [--fetch]` prints the
  checked path.
- **A rung** is a concurrency the client holds (`--request-rate inf --max-concurrency RUNG`); `--loads
  chat=12+16+24` names them. **A pass** is a load at a rung, `<load>@<rung>`, served REPS times (six) in one server
  lifetime, each from an empty prefix cache, every request decoding to its length (`--ignore-eos`).
  `<load>@<rung>/rep-<r>/result.json` is the client's detailed result less each request's text and inter-token times
  (`UNKEPT`), which the client saves outside the run's directory. `STOP_AT=TIME` starts no pass the arm can't finish
  by then, and `meta.json` says where it stopped (`stopped`).
- **The cost** of an arm over `compiled` at a load (`serve_tax.serving_cost`): stock's output tokens a second over
  the arm's, less one, at the rung where stock's mean is highest (`serve_tax.saturated`), the kit's paired ratio
  (`verity_bench.overhead.paired`) with its 95% interval; six reps are the fewest that have one. Whether stock is
  saturated there is said on each load's line (`serve_tax.peak`) and read by no verdict. **The cost within the SLO**
  (`serve_tax.within_slo`) is stock's best goodput over the arm's, less one, each at its own best rung, in no verdict.
- **The Commit period** of an arm with a boundary commitment is 30 s (`WINDOW_S`), shorter than a pass, so a pass
  holds its requests' commits; a short period counts a period's fixed work more often, so the cost errs high.
- **The number** is the larger of `chat`'s and `long`'s costs, labelled `no repeated prefix`, and is never given
  without the row on a repeated prefix: where `prefix` has not run, the JSON's `value` is null and each load's cost is
  still printed.
- **The row on a repeated prefix** (`serve_tax.prefix_row`): the arm's cost over stock on load `prefix`, no target
  and no verdict. The load is four planned requests (`serve_tax.PAIRS`): two prompts near the context limit of
  131,072 tokens, each sent again with another ending, from the client's `timed_trace` dataset (64-token blocks by
  id), one request in flight; it is labelled `scaled down`. `--dataset prefix=FILE` serves a table of planned
  requests instead (`serve_tax.read_plan`: a line a request with `at_s`, `prompt`, `output` and, where it repeats an
  earlier prompt, `after` and `blocks`; no token, no text), each sent at its arrival time (`prefix@0`); where stock
  kept up the cost is the two latencies, else tokens a second. `prefix_plan.jsonl` is the full-size table, which
  `prefix_plan.py` makes from the plan `prefix_plan.source.json` names. It is served in a job of its own (`--loads
  prefix`), joined to the number's by `WITH=`.
- **The verdict** of a load against the model's target (`Model.target`, or `--target PERCENT`): `meets` where the
  interval, widened at each end by `compiled-again`'s noise floor, is at or under it, `misses` where all of it is
  over, else `cannot tell`. The number misses where one load misses and meets only where both meet. A model's target
  is the sum of its parts (`Model.target_parts`), each the cost model's points for some changes
  (`serve_tax.CHANGES`, marked by `serve_tax.PART_BASES`); the output puts beside each part the step of an arm that
  turns on that part's changes alone, or `not measured`. A cost is compared only where its arm has every part's
  changes on and none that no part counts (`serve_tax.not_in_target`); otherwise its verdict is `not comparable`, as
  `two-stage`'s and `tick-certifier`'s are.
- **The arms** are by default `compiled`, `compiled-again` and `two-stage`, the cost of the last named. `--arms all`
  adds `record`, `no-prefix-cache`, `boundary-rows` and `canonical-topk`; each arm's cost is printed over stock and
  over the nearest arm above it that ran. A job of `compiled` alone finds the rungs where stock is saturated.
- **What it leaves out** (`serve_tax.NO_ARM`) is printed under the number. The arms that need the corpus's client
  (`serve_tax.corpus_only`) aren't served by vLLM's.
- **The arm behind the network attester,** `tick-certifier`, is served by two commands, `--side server` on the node
  and `--side client` on the network attester's host (`serve_tax.ATTESTER`, `cell_shim`); its schedule
  (`serve_tax.CELLS`) paces every answer.

`serving_cost.txt`'s first line is the number with its label, interval, target and verdict, then the row;
`serving_cost.json` holds `value`, `unit`, `commit`, `run`, `prefix` and `label`. `serve_tax.py cost ARM_DIR...
--json` reads it from finished arm directories of one or more jobs (`WITH="OUT_DIR ..."`). The run's `result.json`
(`serve_tax.result_of`) holds each load's cost as a measurement named by the load and the number under the model's
metric id (`Model.metric`), and the row as `prefix`; a job missing a load of the number writes no entry under the
metric's id. `gpus.csv` names the cards.

### The recipe's line and the agentic load

`prod-record`'s cost over `prod` holds the top-k's with the record's and, sampled, what the seeds move; `prod-seeded`
(`prod` sent the seeds) and `prod-trace` (`prod-record` with vLLM's own top-k) read those apart, and neither is an arm
a replay is promised for. An arm is costed over the nearest stock arm above it (`serve_tax.STOCK`, `stock_of`), with
that stock's twin as its noise floor; `cost` refuses arms that different builds of vLLM served. Under `SAMPLED=1` the
client sends each arm that keeps the record, and `prod-seeded`, each user's seed (`serve_tax.user_seed`,
`sends_seed`, `Arm.seeds`), made from the user's name and, under `LIFETIMES`, the lifetime's number, so each lifetime
samples text of its own.

The loads `agentic`, `agentic-full` and `agentic-256k` are a coding agent's recorded sessions: SemiAnalysis's AgentX
traces (`serve_tax.AGENTX`, Apache-2.0), each request its prompt's and output's tokens and an id for each 64-token
block of its prompt, no token and no text; the client makes a block's tokens from its id, so a turn's prompt begins
with the turn before it and the prefix cache serves it. A session is cut at the first request past the load's context
(131,072 tokens for `agentic`, the model's own for `agentic-full`, `serve_tax.session_lines`); `agentic-256k` reads
the publisher's cut for 262,144 (`serve_tax.AGENTX_256K`). The load is closed-loop: its rung is its users (`--loads
agentic=4`), each a client with one request in flight, sending its turns in order; `PASS_PROMPTS=agentic=N` is the
turns a user sends a pass (`agentic-256k` 12, the others 24, so four users' sessions fit the KV pool). A pass's rate
is its tokens over its seconds from its users' first send to the last answer (`serve_tax.merged`). Sessions loads
share a job's servers (`--loads agentic=4,agentic-256k`), each with its own `serving_cost.<load>.{json,txt}`.

`cost` on such a load prints `serve_tax.session_cost`, whose unit is a server lifetime: a lifetime's cost is the
arm's seconds for the passes both arms counted in it over stock's, less one; the cost is their mean with Student's t
95% interval over the lifetimes, and the verdict against `--target` or `serve_tax.SESSION_TARGET` reads its upper end.
Beside it, in no verdict: the cost over passes taken as independent, the spreads, the noise floor, the shares of
prompt tokens planned to repeat and served from each side's cache, each side's tokens a second a GPU, the engine
steps a pass took, and the share of draft tokens accepted. It gives no verdict where the sides did not do the same
work (a request unserved, other counts of output tokens, other cache shares), and where an arm kept the served ids
it counts the requests that went on past an end-of-text id.

`LIFETIMES=L` serves the arms `L` times, each a server of its own, in the arms' order and then turned round, so the
two arms' lifetimes are neighbours in time; `TURNED=1` begins turned round. `LEAVE_OUT=N` leaves each lifetime's
first `N` passes out of every figure, and `WARM_S=0` sends no warm-up. Two lifetimes an arm are the fewest that give
the cost an interval.

`SWITCH_AFTER=N` closes an epoch arm's epoch after each lifetime's `N`th pass (`close_epoch`), so its later passes
are served with it off; an arm with no epoch only marks those passes. Each pass and each lifetime's `meta.json` says
which side it is (`switched`), and at the switch an epoch arm's `meta.json` keeps the epoch's own record of its
counted passes before it (`record_of`: its boundaries' costs, as `epoch.py` reads them, its records' seconds on the
engine's thread, and those passes' serving seconds). A switched job prints no cost here: its cost is `prod_repro`'s
(its README, "A cost read inside each lifetime").

A sessions load's closed-loop users batch differently from pass to pass. `ARRIVALS_FROM=PASS_DIR`, not the load of
record, repeats the schedule instead: one client sends every user's turns, each at its offset in an earlier pass
(`arrivals_from`, that pass's `user-<j>/result.json`), whatever the answers before it, and a pass's serving time is
its requests' latencies summed (`requests_s`, which the switched cost reads).

### Everything on at the recipe's line

`prod-all-on` is `prod-record` with admission on the certified tick and the edge snapshot, costed over `prod`. Its
record, points and metrics say what is on and off (`parts`, `serve_tax.parts_of`); its verdict is `not comparable`,
since the commitment of values is off and the served ids are on.

- **The network attester's egress pacing: off.** A stand-in release front (`release_front`) numbers each completion,
  puts it in the 100 ms bucket of its arrival and streams the buckets' watermark to the server's tick; no answer is
  paced.
- **τ.** τ_sat and τ_free are 0.9 and 1.1 times the mean engine cycle of a `prod-record` step trace (`serve_tax.py
  tick OUT/prod-record.1 --load agentic@4` prints them), given as `TICK_MS`. `TICK_RULE='{"token_ns": N}'` also
  advances the tick's clock per non-draft token a step schedules (`engine.admission.non_draft_tokens`).
- **The edge snapshot** every `EDGES_EVERY_S` seconds of a load's serving (`servetax_plugin.edge_load`): the engine
  drains and every rank's KV cache is hashed and copied to host (`KV_COPY=all`). The cost model prices one every
  600 s (`serve_tax.PRICED_EDGE_S`); each load's metrics hold each edge's pause (`edge_pause_s`).
- **Counts.** Each pass's `meta.json` holds `counts`: what the tick admitted and deferred, the gate's events, each
  process's top-k calls. Its server refuses `/reset_prefix_cache`, so each pass waits `serve_tax.IDLE_S` and the
  engine empties the cache at its first request (`idle_reset`, `prefix_cache_reset`).

### A serving profile

`--profile NAME` (`coding-agent`, `chat` or `fixed-size`) serves a profile of `benchmarks/production.toml` through
`verity_bench.profiles` (`serve_tax.profile_run`): it sets the stock arm, the load, the sampling and the bounds a
request is counted within, and refuses the flags it fixes, each refusal naming the flag. The card is the card file
whose driver name nvidia-smi gives (`profile_card`). It runs on a machine that is not ours under `research run
--local-only` (`benchmarks/README.md`), with `VENV` naming the pinned vLLM and the commit from `--tree-sha` or
`RESEARCH_SOURCE_COMMIT`.

- `--find-load` serves stock alone over the profile's ladder (`[profiles.NAME.ladder]`) and prints the file's line
  for this card, the profile's version raised by one and the digest `tests/benchmarks/harness/test_profiles.py` pins;
  it edits no file. A profile whose load is `not found yet` refuses `--feature`.
- `--feature NAME [KEY=VALUE ...]` names a configuration's component and settings as `verity config check` states
  them; the job serves stock and the arm whose `feature` that is (`serve_tax.feature`), two lifetimes each, three reps
  a lifetime, and writes the result (`serve-tax-profile/v1`) under the model's metric id: our extra card time a token
  (`serving_cost` or `session_cost`), the latencies, and the share of requests within the bounds. A component no arm
  serves yet raises `NotImplementedError`, naming its goal; an arm that refuses the profile gives `cannot run` in the
  refusal's words. The passes are planned within the model's `cap_minutes`.

Pearl+ on Llama 3.2 1B, coding-agent, on an H100 or H200 (Pearl+'s kernel is sm_90's): find the load and land its
line; reserve two salt-only sessions at the challenger gate, one a lifetime
(`verity.protocols.accounting.compute.pouw.prover.serving.coins.window.reserve_salt` through
`verity_vllm.pipeline.commit_coins.ChallengerGate`); then serve the pair with `SCHEME_SETTINGS`, one object a
lifetime holding the gate command, the kernel directory
(`verity/protocols/accounting/compute/pouw/prover/kernels/pearl_c_sm90`), the challenger `127.0.0.1:0` and that
lifetime's reserve. GLM-5.3's `prod-pearl-plus` is refused at the plan (vllm's goal
`vllm/scheme-on-in-vllm-server`).

### Replays, restores and the epoch

`replay.py` replays one load of a record arm on an empty engine under its recorded schedule (each request added
before the step it arrived before), compiled or eager, and counts the step rows and tokens that differ. Its prompt
ids come from the plan and its served ids from the corpus client's `client.jsonl`, or, for a pass vLLM's client sent
(`REPLAY=agentic@4`), from an arm whose server kept them (`REPLAY_FROM=OUT/prod-record`, `server/ids.PID.jsonl`). An
arm on the canonical top-k is replayed on it (`replay.served_under`). A request served with a sampling field the
replay does not give its engine is refused (`verity_vllm.adapter.unapplied`), and so is an arm that cuts at window
edges (`prod-carried`): its cut counts every schedule of its engine, so a second engine cuts at other steps.
`REPLAY_MODES` lists the modes, one listed twice comparing its tokens with the first's; `REPLAY_LOGPROBS=1` compares
logprobs bit for bit; `REPLAY_CAPTURE=ID,...` takes those requests' logits rows at every rank's sampler
(`replay.py --capture`). `REPLAY_FROM` with no `ARMS` replays an earlier job's window alone. Every engine `run.sh`
starts runs with `TORCHINDUCTOR_DYNAMIC_SCALE_RBLOCK=0`, since Inductor's runtime `R0_BLOCK` choice changes a
reduction's order.

`restore.py` starts mid-traffic: it puts a restore arm's boundary state at one edge into a fresh engine (the KV bytes
into the same block ids, then the state, `boundary.restore`), replays to a later edge and compares every step's
schedule, every sampled token and its logprob's bits, and at the far edge the KV pool's root, each block's
fingerprint, the block pool and every dumped leaf (`boundary.py`'s docstring). A restore arm (`EDGES_S`, `SAVE_KV`,
`RESTORE`, `NUM_GPU_BLOCKS`) takes its edges at fixed seconds; `KV_DIR/<arm>/` holds the `SAVE_KV` edges' bytes and
state. `rebuild.py` starts from a host copy of the K/V pages and the step record alone: each held request re-added
with its outputs so far, its computed prefix's pages copied in as a KV connector's load does; `--at-step S
--mirror-out DIR`, then `--from-mirror DIR`, starts inside the block. At TP > 1 each rank takes its part through
`collective_rpc` (`boundary.rank_pool`, `boundary.rank_take`) under the edge's one key.

`epoch.py` takes the epoch an arm recorded through the protocol's steps over the adapter's interface (`EPOCH=ARM`,
into `OUT/epoch-ARM`; `EPOCH_FROM=OUT_DIR` with no `ARMS` takes an earlier job's arms' epochs alone): it registers the
compiler for φ, compiles the circuit description from the advice and times it against the engine's steps, reads
every stage-one block's values back from storage and commits them, and samples `EPOCH_STAGE_ONE` blocks with its
coin. Each sampled block is replayed on a second engine built as the served one, eager and sized as its CUDA graphs
were (`epoch.second_engine`), which the adapter refuses where the replay's tokens or K/V are not the served ones; the
replay's observer hashes every value every step's calls produce on every rank, and the driver commits those digests
before it samples `EPOCH_STAGE_TWO` values among them. Two more replays rematerialize each sampled value's Call, and
with `EPOCH_CHECK` each sampled Call's Definition is evaluated and held to its results. A sampled value passes where
it is a wire or an agreeing Call; a call no Definition states, a fold that fails and a Call that disagrees each fail
the epoch (`passed`). `EPOCH_INTERIOR_STEPS` samples that many steps of each block, `EPOCH_FOLD_S` bounds a fold,
`EPOCH_WORKERS` runs folds at once, `EPOCH_MAX_S` bounds the whole step, and `EPOCH_CARD` names the card where the job
has none. `epoch.json` holds what each step took, what the boundaries cost of the serving (`serve_tax.edges_in`,
`cost_of`), each sampled block's values by what produced them, each folded step held to the description compiled
before the coin (`described`), and what of the served launch φ leaves out.

### What it writes

Under the job's `out/`: `plan.jsonl`, one directory per arm with its `meta.json` (the server's command, the plugin's
changes, τ, versions, each load's start, and under `settings` the integration's value settings in force,
`verity_vllm.settings.record`), `server/` (the server's log and the plugin's records) and
`<load>/rep-<r>/client.jsonl` or `result.json`; then `table.md` and `table.json` (`serve_tax.py table`): per arm and
load, tokens and requests a second, goodput, TTFT and ITL at p50 and p99, each a mean with a 95% interval, the
requests not served, each load's schedule (the engine's counters from `/metrics` before and after it), the GPUs' busy
seconds (`gpu`) and each arm's tax against `compiled` and its parent. `replay-<mode>/replay.json` has the replay's
counts and differing requests, `<arm>-replay/restore.json` the restore's comparison, and `server/edges.<pid>.jsonl`
a restore arm's edges. A finished run's large files are evicted to its files artifact (`run-files.evicted.json`);
`research data fetch ART --path GLOB --to RUN_DIR` puts them back.

## Try it

~~~sh
uv run benchmarks/serve_tax/serve_tax.py --help
~~~

It prints the runner's commands: `run`, `cost`, `table`, `passes`, `dataset`, `standin`, `tick` and the rest. On a
node, under `research run`:

~~~text
research run --on NODE --source . --cwd source -- bash benchmarks/serve_tax/run.sh --model glm53
research run --on NODE --source . --cwd source -- bash benchmarks/serve_tax/run.sh --model llama32-1b --arms 'compiled compiled-again record'
research run --on NODE --source . --cwd source --send C4.json.gz --env CAPACITY=1 -- bash benchmarks/serve_tax/run.sh
LIFETIMES=6 LEAVE_OUT=1 WARM_S=0 bash benchmarks/serve_tax/run.sh --model glm53 --arms "prod prod-record" --loads agentic=4 --reps 6
SAMPLED=1 PASS_PROMPTS=agentic=4 TICK_MS=SAT,FREE EDGES_EVERY_S=60 LIFETIMES=8 LEAVE_OUT=1 WARM_S=0 \
  bash benchmarks/serve_tax/run.sh --model glm53 --arms "prod prod-all-on" --loads agentic=4 --reps 2
research run --on NODE --source . --cwd source -- bash benchmarks/serve_tax/run.sh --model llama32-1b \
  --profile coding-agent --find-load
~~~

`SERVE_VLLM=52aeb5806` serves on vLLM v0.34.0rc1 instead, in the environment
`adapters/vllm/verity_vllm/ops/vllm_env.sh` installs. On a Slurm node, under `research run --local-only`, there is no
gpu-lease: the job waits for its own cards.
