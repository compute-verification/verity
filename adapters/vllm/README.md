# verity-vllm

The vLLM adapter makes a vLLM serving engine a workload Verity can audit: it compiles each epoch's advice into one
circuit description, records the advice and the values while vLLM serves, and supplies the values of the blocks the
prover asks for by replaying them on a second engine. It commits, samples, proves and decides nothing.

The guarantee: none of its own; it holds what completeness rests on, and its completeness tests
(`tests/adapters/vllm/tests/properties/`) hold its circuits to what the engine computes.

Not yet: one place for dispatch by family (`dispatch/` and the `tracing/` rules both choose); `base/messages.py` is a
second interface to the prover beside `adapter.py`.

## Pieces

| piece | what it is | where |
| --- | --- | --- |
| the interface | `Adapter`: the registration inputs, and each epoch's advice, circuit in Core's form and block values | `verity_vllm/adapter.py` |
| what it serves | the one model at its revision and precision, its window class, and the door that reads a dataset through | `verity_vllm/serves.py`, `serves.json` |
| base | the refusal type, the logger, the environment settings, the schema ids | `verity_vllm/base/` |
| models | each family's declared facts, the checkpoints' configs and pins, the workload files | `verity_vllm/models/`, `manifests/`, `workloads/` |
| dispatch | the declared target (`TargetProfile`), the cards and devices, and the kernel each call runs | `verity_vllm/dispatch/` |
| the recorder | vLLM plugins in the engine core: the step trace, the epoch's advice and values, the cut at each boundary | `verity_vllm/recorder/` |
| the compiler | the registered compiler: a workload's facts φ, and the advice compiled into the circuit description | `verity_vllm/compiler/` |
| the replay | the adapter's record of an epoch, a second engine that re-runs a block from its first boundary, and the fold of its log into Calls | `verity_vllm/replay/` |
| the checks | completeness checks: each Call evaluated on its captured operands and held to its results | `verity_vllm/check/` |
| the tracer | the vLLM half of the PyTorch-to-circuit translator; no piece imports it | `verity_vllm/tracing/` |
| its circuits | the Definitions the compiler names | `library/circuits/op_circuits/` |
| its tests | one directory per piece, the lints in `lint/` | `tests/adapters/vllm/tests/` |

Each piece imports only itself and the pieces below it, in the order base, models, dispatch, recorder, compiler, then
replay and check; `adapter.py` and `serves.py` are the top (`tests/test_vllm_layout.py`).

## What varies

| implementation | the compiler | the recorder | the replay |
| --- | --- | --- | --- |
| Llama-3.2-1B, bf16 (`serves.json`) | exists | exists | exists |
| GLM-5.3, FP8, eight ranks | exists | exists | exists |

A new implementation supplies: its family's facts (`models/family_facts.py`), its target's kernel choices (`dispatch/`)
and the compiler's rules for its layers.
Fixed for every implementation: the interface (`adapter.py`), the advice's record format and the circuit format.

## Interfaces

- From the workload: the checkpoint, pinned in `manifests/checkpoints.json`; the requests, read from an input dataset
  through the door (`serves.door`); the engine's declared target.
- From the configuration: the window class, and the workload's facts φ (`compiler/phi.py`).
- It gives, to the prover only: the compiler by digest, its advice's format and length limit and the registered
  values; then each epoch's advice, its circuit in Core's form (`compiler(advice)`, joined from its ranks) and the
  values of each block of its partition asked for (`Epoch.materialize_io`).

## Try it

~~~sh
uv run pytest tests/adapters/vllm/tests/test_adapter.py
~~~

The interface on an epoch's record written by hand, with stand-ins for the replay: `25 passed`, with no GPU.
