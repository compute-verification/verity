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

You add an entry. You do not edit the plan, the circuit emitter, the alignment or the recorder's trace.

| you found | you add | what tells you it is right |
| --- | --- | --- |
| a launch differs (grid, symbol, writes) | the kernel's `Signature`, in `kernels/` | `launch-diverged` names the step, rank and launch |
| another kernel on this card or build | a `Kernel` and its `Choice` row, in `kernels/dispatch.py` | `no-kernel`; the row's evidence test |
| two operations fused into one launch | a `Choice` over the run of operations | the alignment |
| a new model | an `Architecture`, in `model/architectures.py` | `undescribed-model`, `unmapped-parameter` |
| a new layer kind or drafting method | a program or a drafter, in `compiler/programs.py` | `no-program` |
| vLLM's API moved | a build file in `recorder/builds/`, and its hook sites | `hook-site-missing` |
| a value the hardware decides | a `Pin`, in `pins.py` | `pin-missing`, before serving |
| a new configuration | a table in `supported.toml` | `configuration-malformed`, `card-mismatch` |

From outside the package, pass the same entries in:

~~~py
adapter = Adapter(configuration, store, checkpoint, second_engine, advice_bits, DEFAULT.with_(choices=[row], pins=[pin]))
~~~

Fixed on purpose: `Adapter` and `Epoch`, the advice format, and the circuit format, which is Verity's.

## Status

- Supported: `glm53-fp8-b300-tp8-mtp5` (GLM-5.3, FP8, eight B300s, MTP drafting), the one table in `supported.toml`.
- Not yet: nothing has served on a GPU.
- Not yet: a real model's circuit is refused `unstatable-wiring` until Verity's circuit form can state its wiring.
