# verity-vllm

The vLLM integration (`verity_vllm`) serves vLLM under Verity. It pins one vLLM engine (`config.VLLM`). Its interface
to Verity is `Adapter` and `Epoch` (`verity_vllm/adapter.py`); the serving plugins vLLM loads by name record each epoch
(`pipeline/epoch_plugin.py`, `cut_plugin.py`, `carried_pool.py`); the compiler compiles an epoch's advice into its
circuit's description (`program/predict/epoch_circuit.py`); and the Definitions (`definitions/`) with the kernel facts
(`engine/profiles/family_facts.py`) are what the circuit is written in. The subprotocols install on the engine as
adapters, and PoUW's useful-work arms run at every linear layer. Verity itself knows nothing of vLLM.

## Entry points

- **The serving plugins** (`verity_epoch`, `verity_cut`, `verity_carried_pool` in `pyproject.toml`'s entry points) record
  an epoch while vLLM serves; `benchmarks/serve_tax/run.sh` serves with them.
- **`verity-vllm COMMAND`** (`verity_vllm/pipeline/cli.py`, or `python -m verity_vllm.pipeline.cli`): every tool here is a
  subcommand of this one command line. `verity-vllm --help` lists them all. `COMMANDS` maps each to its module, whose
  docstring documents it. The commands to start from:

| command | does |
| --- | --- |
| `call-match` | the one probe: every Call of a capture evaluated on its operands and held to the capture |
| `predict` | the Programs of a workload predicted from φ alone |
| `advice` | a served run's advice, from its step trace and Commit record |
| `block-counts` | a day's inference blocks, judged against its declared c, k and n |

**`verity_vllm.LLM`** (`verity_vllm/llm.py`) is the pinned engine as a library, constructed and called like `vllm.LLM`:

~~~python
from vllm import SamplingParams
from verity_vllm import LLM

llm = LLM("unsloth/Llama-3.2-1B", revision="9535bd9b1d1dea6acafbdc4813b728796aeb28da")
outputs = llm.generate(["The capital of France is"], SamplingParams(temperature=0.0, max_tokens=16))
~~~

`model` and `revision` (its full commit sha) must be pinned in `manifests/checkpoints.json`. The class docstring
documents each option it takes: `tensor_parallel_size`, `max_num_seqs`, `max_num_batched_tokens`,
`long_prefill_token_threshold`, `max_model_len`, `gpu_memory_utilization`, `kv_cache_memory_bytes`,
`enable_chunked_prefill`, `enable_prefix_caching`, `async_scheduling`, `enforce_eager`, `execution`, `engine_class`,
`dtype`, `quantization`, `compilation_config`, `attention_backend`, `attention_config`, `moe_backend`, `seed`,
`protocols` and `protocols_config`. Any other option raises `TypeError`. `LLM.from_spec` builds the same engine from an
engine spec (`verity_vllm/engine/spec.py`). Outside code imports only the public modules (`PUBLIC` in
`tests/test_vllm_public_api.py`), and from each only its `__all__`.

## Replay

Under the two-stage design (`GLOSSARY.md`), serving commits only what each replay block reads and writes at its edges.
After the first stage samples replay blocks, the developer replays each sampled one and registers its interior, and the
second stage samples proof blocks inside it. Here a replay block is one request, from its first engine step to its
finish inside one served window. The parts, in the order they run:

- **The boundary commitment at serve** (`verity_vllm/pipeline/boundary_rows.py`). For each request that finishes in a
  window, the engine core keeps two hiding rows: its ingress (the prompt's length, the sampling inputs and seed, the
  prompt's token ids) and its egress (how many ids were served, why it finished, the ids). The requests of one size
  class, prompt and output lengths rounded up to powers of two, are one registration. A window closes after its
  length, when no request is running, or at stop, and a thread of its own commits it. A request still running is
  carried to the next window, so a replay block never crosses one. A scheduler that caches prefixes commits the
  same rows; it is refused only with history tables, which hold a request's latent rows from position 0, where a
  request served from the cache computes none before its hit's end.
- **The schedule** (`verity_vllm/engine/step_trace.py`). The in-process engine core records what the scheduler decided
  at every step: each arrival, each step's rows in the model runner's order with their first positions and lengths,
  preemptions, cache hits and finishes. Recording changes nothing the engine does. The schedule reaches an audit as
  advice: `verity_vllm/pipeline/advice_windows.py` commits an advice's encoding as hiding rows, with only their root
  and the length in bits public and the registered compiler's digest bound beside them.
- **The replay** (`benchmarks/serve_tax/replay.py`). A served model's kernels need not be batch invariant: a request's
  bits can depend on the requests that shared its steps. So the replay re-runs the whole window, not the sampled
  request alone. It starts the served engine again in one process from the trace's header, adds every request under
  its served engine id, prompt, sampling inputs and seed right before the step it arrived before, and lets the
  scheduler decide the rest as it did. It then compares its own step trace and every sampled token with the served
  ones, and `replay.json` says where they differ.
- **What keeps it bit for bit.** Both sides run the engine profile of `verity_vllm/engine/env.py`, which gives each
  switch's reason: Model Runner V2, the engine core in-process, Inductor's reduction tiling fixed. Both run with
  `PYTHONHASHSEED=0` and request ids not randomized, because the scheduler iterates sets of request ids. A model whose
  sparse attention selects positions by a top-k over more keys than it keeps is served and replayed with the
  canonical top-k plugin (`benchmarks/dsa_topk/`), since the stock kernels' selection can vary from run to run.
- **The stages around it.** The verifier's stream refuses a size class's boundary commitment, a two-stage docket, by
  name at its registration, before any coin (`levels.TWO_LEVELS_REFUSED`).

The commands are `benchmarks/serve_tax/run.sh`'s, and its header documents each variable. `ARMS=two-stage` serves with
the boundary commitment, which it writes under `PRIVATE/two-stage/boundary`. `REPLAY=LOAD REPLAY_FROM=ARM_DIR
REPLAY_CAPTURE=ID,...` replays that load's window alone and captures the named requests. A replay block that is a span
of positions inside a request, and a served prefix-cache hit, are not on this path.

What a replay costs is measured, and no figure is kept in the tree. `replay.json` holds the served window's seconds
beside the replay's and the engine's start. `benchmarks/serve_tax/tp_restore.sh` serves, restores a fresh engine from a
snapshot taken at a window's edge and replays to the next edge; its `restore.json` holds the seconds of the build, the
restore and the replay. For an engine in one process, `benchmarks/serve_tax/restore.py` and `rebuild.py` also write
the replay's busy GPU seconds beside serving's for the same steps; a tensor-parallel replay has no such counter. The
planner prices a sampled replay block's replay from the model's `replay` card (`benchmarks/spot_figures/cards/`) in
`benchmarks/spot_figures/total_cost.py`.

## Where to look

One line for each subpackage of `verity_vllm/`, and for what sits beside it:

~~~text
verity_vllm/
  llm.py             LLM, the pinned engine as a library
  config.py          workload files, checkpoint pins, protocol names; settings.py: every environment variable it reads
  errors.py, log.py  the one refusal type (Refused); the logger every library module logs through (init_logger)
  target_family.py   the target-family preflight: a workload's device class, held against its Build and its pod's GPU
  engine/            the pinned engine: its build, profiles, served switches (served.py); hooks.py owns every runtime patch
  adapter.py         Adapter and Epoch, the interface to Verity
  pipeline/          the serving plugins (epoch_plugin, cut_plugin, carried_pool), the boundary rows, the advice, cli.py
  definitions/       the Definitions (registry/) and their numerics, each with its circuit-check sidecar
  compiler/          the scheduler as Boolean Definitions
  program/           Programs: the torch frontend (frontend/) lowers the served model onto registered Definitions
    predict/         the compiler: an epoch's advice to its circuit (epoch_circuit.py), the Programs from φ alone
  query/             the query of record (required.py), which cuts each Call into proof blocks; the required-value manifest
  correspondence/    where each Call lives at runtime: its module, graph node, slot and view
  observe/           the observer's capture of an engine run, folded back into a Program (fold/) for the Match
  acquire/           value acquisition: the sources a served value is read from
  commit/            the Commit: the GPU committer (committer/) and the rows-sha512 scheme (step_rows.py)
  check/             a recording read for its Calls' values (match/recorded.py), coverage, weights of record
  protocols/         the subprotocols' adapters: SPOT, PoUS, PoUB's node store on the engine (poub/)
    linear/          the linear-layer executor's interface
  records/           typed records, one for each kind one tool writes and another reads
  ops/, pins/        pod scripts (pod_bootstrap.sh builds a GPU node's runtime at the pin, vllm_env.sh the environment
                     of another build of engine.stock.BUILDS beside it); each workload's served pin per device
workloads/           workload files, each a fixture in the evidence store, read through config.workload_file
manifests/           checkpoint pins (checkpoints.json), workloads of record (records.json), Definitions, capture maps
tools/               scripts run by path: ratchet_gate.py
~~~

The suite, `verity-vllm`, is under the root's tests: `tests/adapters/vllm/tests/`, a directory for each subpackage, with the
ratchets in `lint/` (`tests/adapters/vllm/tests/lint/README.md`).

Imports point down a fixed layer order, with `pipeline` at the top and `config` at the bottom:
`tests/adapters/vllm/tests/lint/test_p09_layering.py` states the order and holds the package to it.

## Running

`uv sync --all-packages --extra torch-cpu` installs it with CPU-only torch. The `torch` extra is the CUDA build, and
vLLM serves only on a GPU node, whose runtime `verity_vllm/ops/pod_bootstrap.sh` builds; it records the environment's
path for this user (`${XDG_STATE_HOME:-$HOME/.local/state}/verity-bench/venv`, which the benchmarks' `env.sh` reads), and
`--record-venv PATH` records one a machine bootstrapped before it already has. The tools read their inputs
relative to this directory, so run them from here. The suite runs from its own directory, remotely like every suite
(`uv run tools/check/suites.py verity-vllm` from the root).

## Vocabulary

Serialized field names (`member`, `op_path`, `output_member`, `query: Q_module_v1`, `weights_pin`, `vu_*`) keep their
older spelling, since a header string inside a digested document changes its digest. Prose uses these words:

- **Call**: one application of a Definition inside a Program. **Value**: an input or output of a Call.
- **Required values**: the values on proof-block boundaries, the prescribed inputs and what a protocol requires. The
  **required-value manifest** (`manifest.json`) lists them, and the **acquisition plan** says where to take each.
- **Runtime occurrence**: one execution of a Call, keyed by `op_path`, `output_member`, invocation, step, request and
  rank. **Value acquisition** takes a required value's bytes there; **value observation** does the same for the Match.
- **Workload**: what the code calls a row (`verity-vllm row`, `config.RowConfig`, a row id): its requests and sampling,
  with the checkpoint, engine arguments and target that serve them.
- **Family** and **kind** name circuit Definitions and query families, many of them serialized fields.
