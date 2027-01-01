# verity-vllm

## vLLM with its program

~~~py
from verity_vllm import Request, Room, VerityVLLM
from vllm import SamplingParams

model = VerityVLLM(dict(model=path, dtype="bfloat16", max_model_len=64), Room(requests=8))
model.program                                       # fixed before anything is served
run = model.serve([Request(prompt, SamplingParams(temperature=0, max_tokens=8))])
run.tokens
run.inputs, run.outputs, run.advice                 # of the program
run.materialize(run.kernels()[:3])                  # the values at the edges of any kernel calls

with model.listen() as server:                      # vLLM's own HTTP server, at server.address
    ...
server.runs                                         # each a run of the same program
~~~

`VerityVLLM` takes vLLM's own engine arguments and sampling parameters. `Room` is the most the program holds.
`gate=` puts network accounting in front of vLLM's scheduler, and `linear=` puts compute and memory accounting in its
linear layers. Neither changes a file of vLLM's.
The scheduler is written once in `mirror/scheduler.py`, and the model is traced from the one vLLM loaded.
[The evidence](../../experimental/evidence/serving/README.md) compares it with vLLM bit for bit and says what is not
expressed. It runs tiny models on a CPU, with kernels whose order of additions is stated. It does not describe a GPU's
kernels or several workers, so the adapter below is still the one for those. It will be removed as this one
covers it.

## The older adapter

Makes a vLLM server a workload Verity can audit. For the benchmark, start with the
[inference guide](../../benchmarks/serving/README.md). It separates replay correctness
from the cost of serving and includes a CPU walk-through.

While vLLM serves, a plugin records what the scheduler chose. The adapter compiles that record into one circuit and
replays any block the prover asks for. It commits, samples, proves and decides nothing: Verity does.

~~~py
from verity_vllm.adapter import Adapter
from verity_vllm.configuration import load
from verity_vllm.extensions import DEFAULT

adapter = Adapter(load("glm53-fp8-b300-tp8-mtp5"), store, checkpoint, second_engine, advice_bits, DEFAULT)

epoch = adapter.begin_epoch()                       # vLLM serves; the plugin records
epoch.end_epoch()                                   # the advice closes and compiles
epoch.circuit                                       # the epoch's Program in Verity's circuit language
values = epoch.materialize_io(epoch.blocks[:2])     # {block: (inputs, outputs)}
epoch.release_values()
~~~

A salted request carries `"salted":true` in its arrival record. The scheduler uses the salt
when hashing the first cached block. Replay reads the original string from the private
`sampling/<request>.salt` JSON file for both waiting and newly arriving requests. The file
is released with the sampling values. A missing or malformed file refuses replay.
Unsalted arrivals retain their previous byte representation. Older recordings that
lost the original salt cannot recover the namespace from advice alone. Use the same
vLLM hash algorithm and process hash seed when restoring cached state.

Every failure is one `Refused(reason, detail)`. `verity_vllm/errors.py` lists the reasons.

## Resume a request across replay blocks

A boundary drains in-flight work and preempts active requests. At restoration the
engine loads the cached prefix and recomputes the remaining input. With speculative
decoding, this tail may consist entirely of earlier output tokens. V2 clears drafts
[at preemption](https://github.com/vllm-project/vllm/blob/d9105ea8001e0a6d77a96327d17515bb5791fb36/vllm/v1/core/sched/scheduler.py#L1456-L1462).
The planner gives such a tail one logits row only when the cached length matches
the span start, the last position matches the last sampled token, and the step
has no draft acceptance entry for that request. An ordinary verifying span still
needs its acceptance count.

One case has a different input. When only one token remains, the
[scheduler can pad the row](https://github.com/vllm-project/vllm/blob/d9105ea8001e0a6d77a96327d17515bb5791fb36/vllm/v1/core/sched/scheduler.py#L996-L1017)
to its full verification width. The V2 runner
[clears the proposal buffer](https://github.com/vllm-project/vllm/blob/d9105ea8001e0a6d77a96327d17515bb5791fb36/vllm/v1/worker/gpu/states.py#L106-L117)
on add and [reads those zeros](https://github.com/vllm-project/vllm/blob/d9105ea8001e0a6d77a96327d17515bb5791fb36/vllm/v1/worker/gpu/input_batch.py#L419-L442).
The planner keeps the last real token and binds the following positions to
32-bit zeros. Replay checks any such zeros shifted into the next draft pass.

Within a block, replay compares shifted draft inputs with retained writer rows.
Across blocks it maps each earlier sampler row to the corresponding request,
step and token index in the stored emissions. Replay of the producer checks
those same IDs on every rank. A resumed block can be opened independently.
Only replay of the whole sequence checks both sides of each boundary.

## Start recording after warmup

For isolated benchmark traffic, add `"deferred": true` to the recorder plugin JSON.
Use a fresh private store. Run warmup, wait for all responses to finish, create the
empty file `<store>/start`, then send the first request to record. The next admission
or step checks that no scheduler requests or batches remain. Recording then stays on,
even if the file is removed. Check for the first epoch and verify its outputs before
counting a trial. Omit the option to record immediately.

The hooks and pins remain installed throughout. Allocations during warmup are tracked
so the first boundary can copy cached KV rows from earlier traffic on every rank.
Use only inputs approved for capture, including warmup. This is neither a privacy
boundary nor a stock vLLM control.

## Try it

~~~sh
uv run pytest tests/adapters/vllm/test_e2e.py
~~~

One epoch end to end on a simulated vLLM, with no GPU: recorded, compiled, replayed and checked.

## How it works

One plan, read twice. The compiler turns each step's advice into the plan: every GPU launch each rank will make, the
circuit each launch computes, and where its inputs come from. The circuit is emitted from the plan. The replay runs the
step again on a second engine and checks each launch against the plan; the first difference is a refusal.

| part | what it does |
| --- | --- |
| `adapter.py` | `Adapter` and `Epoch`: the only names Verity calls |
| `model/` | a checkpoint's `config.json` as one description |
| `kernels/` | what each GPU routine launches, and the circuit it computes |
| `compiler/` | advice to plan to circuit |
| `recorder/` | the vLLM plugin that writes an epoch's advice |
| `replay/` | the second engine, aligned against the plan; its launch stream as a file (`stream.py`), aligned again with no engine |
| `extensions.py` | every table the parts read, as one value |

Each part imports only the parts above it (`tests/adapters/vllm/test_layout.py`).

## Extending

You add an entry. You do not edit the plan, the circuit emitter, the alignment or the recorder's trace.

| you found | you add | what tells you it is right |
| --- | --- | --- |
| a launch differs (grid, symbol, writes, rows) | the kernel's `Signature` or its `Argument`s, in `kernels/` | `launch-diverged` names the step, rank and launch |
| outputs differ from the circuit | the kernel's `definition`, or the Definition in `library/circuits/operations` | the row's evidence test |
| another kernel on this card or build | a `Kernel` and its `Choice`, in `kernels/dispatch.py` | `kernel-missing` |
| two operations fused into one launch | a fused `Kernel` and a `Choice` over the run | `launch-diverged` |
| a new model | an `Architecture`, in `model/architectures.py` | `model-undescribed`, `parameter-unmapped` |
| a new kind of layer block | a `BlockKind`: its description, program and weights | `model-undescribed`, `program-missing` |
| another drafter or pass order | a `Drafter`, a program | `program-missing` |
| vLLM's API moved | a build's `VllmApi` in `recorder/builds/`, and its `HookSite`s | `hook-site-missing` |
| an output the engine keeps nowhere | `ViewRule.UNSTORED`, or the `Argument.live` count of its written rows: the replay computes the rest from the call's inputs | the row's evidence test |
| sparse gather rows beyond the counted keys | `ZeroPad` broadcasts one circuit constant over the entire homogeneous port. Replay supplies exactly that many zero leaves. The port has no advice input. | `wiring-inexpressible` |
| an input no call computes and the engine keeps nowhere | an `Advice` port, or a `Wired` port's `rest`, with the canonical choice its Definition admits: the epoch's advice holds it; `advice_bits` charges every advice input at its width, a launch's padding rows included | `advice-too-long` |
| a value the hardware decides | a `Pin`, in `pins.py` | `pin-missing`, before serving |
| a setting that changes what is computed | a variable in `recorder/arming.py`, or the configuration's `environment` | `setting-mismatch` |
| a torch operation that computes nothing | a row of `replay/torch_ops.py` | `launch-diverged` |
| a card, a configuration or a KV format | a card file, a table in `supported.toml`, a `KvFormat` | `configuration-malformed`, `card-mismatch` |

An entry moves three figures, which `benchmarks/serving` measures on the cards: what recording costs, the
launches the replay aligns, and the calls whose template the proof backend's precheck accepts.

A configuration with `like` inherits the named base entry. A list of `capture_sizes` replaces its grid.
Use `capture_sizes = { add = [18, 30] }` to retain the base grid and add only the listed sizes.
The additions must be positive, strictly increasing, nonempty and absent from the base. Both the
checkpoint cache identity and the adapter use the resolved grid. The recorder still checks the actual
engine sizes against that grid. See [testing graph padding](../../benchmarks/serving/README.md#testing-the-cost-of-graph-padding).

Entries from outside the package go in one value, which the adapter and vLLM's processes all read. `DEFAULT` is
`verity_vllm.extensions:DEFAULT`.

~~~py
MINE = DEFAULT.with_(choices=[row], pins=[pin], blocks={"conv": kind})   # in your module
Adapter(configuration, store, checkpoint, second_engine, advice_bits, MINE)
# where vLLM serves:   VERITY_VLLM_RECORD='{..., "extensions": "your.module:MINE"}'
# where it replays:    VERITY_VLLM_REPLAY='{"configuration": "...", "extensions": "your.module:MINE"}'
~~~

These are edits to the core, on purpose: the advice format (a new recorded field, a request's sampling values, the
scheduler's rules), draft verification's rows, the input words' widths, the model's own and the draft layer's weights,
a drafter with a model of its own, the replay's generator restart, the KV copy-out, and the circuit format, which is
Verity's.

## Status

[Supported configurations](supported.toml) describe the model, checkpoint,
vLLM build, drafting and device settings. The full GLM-5.3 configuration
`glm53-fp8-b300-tp8-mtp5` uses FP8 and eight B300s. The seven-layer variants
`glm53-7l-fp8-b300-tp1-mtp5` and `glm53-7l-fp8-b300-tp8-mtp5` use
[generated weights](../../benchmarks/serving/checkpoint.py). The experimental
[capture grids](../../benchmarks/serving/README.md#testing-the-cost-of-graph-padding)
change which CUDA graph sizes are available.

A configuration describes what to run. Assess each recording against the
[review criteria](../../benchmarks/serving/README.md#review-status), including
the replay blocks covered, rank-by-rank checks and any excluded comparisons.
