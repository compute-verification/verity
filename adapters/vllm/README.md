# verity-vllm

Makes a vLLM server a workload Verity can audit.

While vLLM serves, a plugin records what the scheduler chose. The adapter compiles that record into one circuit and
replays any block the prover asks for. It commits, samples, proves and decides nothing: Verity does.

~~~py
from verity_vllm.adapter import Adapter
from verity_vllm.configuration import load
from verity_vllm.extensions import DEFAULT

adapter = Adapter(load("glm53-fp8-b300-tp8-mtp5"), store, checkpoint, second_engine, advice_bits, DEFAULT)

epoch = adapter.begin_epoch()                       # vLLM serves; the plugin records
epoch.end_epoch()                                   # the advice closes and compiles
epoch.circuit                                       # one circuit, in Verity's form
values = epoch.materialize_io(epoch.blocks[:2])     # {block: (inputs, outputs)}
epoch.release_values()
~~~

Every failure is one `Refused(reason, detail)`. `verity_vllm/errors.py` lists the reasons.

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
| `replay/` | the second engine, aligned against the plan |
| `extensions.py` | every table the parts read, as one value |

Each part imports only the parts above it (`tests/adapters/vllm/test_layout.py`).

## Extending

You add an entry, in a data module or through `Extensions`; the table names where.

| you found | you add | what tells you it is right |
| --- | --- | --- |
| a launch differs (grid, symbol, writes, a port's rows) | the kernel's `Signature`, or an `Arg`'s `Window`, `stale` or `Over`, in `kernels/` | `launch-diverged` names the step, rank and launch |
| outputs differ from the Definition | the Definition in `op_circuits`, or the kernel's `definition` | the row's evidence test |
| another kernel on this card | a `Kernel` and its `Choice`, in `kernels/dispatch.py`; for one vLLM build, a `Chosen` on `build.vllm` | `no-kernel`; the evidence test |
| two consecutive operations fused into one launch | a fused kernel (`Arg.part`) and a `Choice` over the run | the alignment |
| a new model | an `Architecture`, in `model/architectures.py` | `undescribed-model`, `unmapped-parameter` |
| a new layer block kind | a `BlockKind` (description, program, regions) in `Extensions.blocks`, named by the architecture | `undescribed-model`, `no-program` |
| an MTP-shaped drafter, or another pass order | a `Drafter` in `Extensions.drafters`, a program in `Extensions.programs` | `no-program`, `no-kernel` |
| vLLM's API moved | a build's `VllmApi` in `recorder/builds/`, and its `HookSite` rows | `hook-site-missing` |
| a value the hardware decides | a `Pin` on the kernel (its variables, or a wrapper factory and its sites); a built extension's digest in `build.extensions` | `pin-missing`, before serving |
| a setting that changes compute | a variable in `recorder/pins.VARIABLES` or the configuration's `environment`; an engine setting in it and the build's `served` | `setting-mismatch` |
| a torch op that computes nothing | a row of `replay/aten.py` | `launch-diverged` |
| a card, a configuration or a KV format | a card TOML; a `supported.toml` table; a `KvFormat` name and its row in the build's `KV_CACHE_DTYPE` | `configuration-malformed`, `card-mismatch` |

`Adapter(..., extensions)` and vLLM's process (`VERITY_VLLM_RECORD`'s `extensions`, `module:attribute`) read one value.

Core edits on purpose: the advice format (a new recorded field, a request's sampling values, the scheduler's rules), the
verified rows, the input words' widths, the model's own and the draft layer's weights, a drafter with a model of its
own, the replay's generator restart, the KV copy-out, and the circuit format, which is Verity's.

## Status

- Supported: `glm53-fp8-b300-tp8-mtp5` (GLM-5.3, FP8, eight B300s, MTP drafting), the one table in `supported.toml`.
- Not yet: nothing has served on a GPU.
- Not yet: a real model's circuit is refused `unstatable-wiring` until Verity's circuit form can state its wiring.
