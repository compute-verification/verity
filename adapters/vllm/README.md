# verity-vllm

The vLLM adapter makes a vLLM serving engine a workload Verity can audit: a recorder inside vLLM writes each epoch's
advice while it serves, the registered compiler turns that advice into one circuit in Core's form with its two-level
partition, and a second engine replays the blocks the prover asks for to supply their values. It commits, samples,
proves and decides nothing.

The guarantee: none of its own; it holds what completeness rests on, and its tests hold its circuits to what the
engine computes.

Not yet: no configuration in `supported.toml` has a recording in its `evidence`.

## Pieces

| piece | what it is | where |
| --- | --- | --- |
| the interface | `Adapter` (registration inputs, `begin_epoch`) and `Epoch` (`end_epoch`, `circuit`, `blocks`, `materialize_io`, `release_values`) | `verity_vllm/adapter.py` |
| the configuration | one supported configuration, every field stated, read by `load(name)`; `Refused` and its reasons; the advice records | `configuration.py`, `errors.py`, `advice.py`, `supported.toml` |
| the model and kernels | a checkpoint's structure from its `config.json`; the kernel each operation runs on the configuration's card | `verity_vllm/model/`, `verity_vllm/kernels/` |
| the compiler | advice in, each step's planned launches, the circuit and its replay blocks and units out | `verity_vllm/compiler/` |
| the recorder and replay | the one vLLM plugin (standard library only) and the second engine, aligned against the plan; every call into vLLM goes through the build's `VllmApi` | `verity_vllm/recorder/`, `verity_vllm/replay/` |
| the extensions | the registries `Adapter` reads (dispatch rows, programs, drafters, region walkers, architectures, hook sites, pins, builds), `DEFAULT` the package's; `resolve` gives a configuration's `Dispatch` and `serving` a build's `Serving`; the compiler's digest covers the source of every entry the configuration resolves to | `verity_vllm/extensions.py` |
| the serving kernels | the canonical DSA top-k selectors the pin `canonical-dsa-topk` serves with, and their build, which a configuration names by its sources' digest | `serving_kernels/dsa_topk/` |

Each module imports only those before it: errors, configuration, advice, store, model, kernels, compiler, the replay's
alignment, then the recorder and the engine edge, then `adapter.py` (`tests/adapters/vllm/test_layout.py`).

## What varies

| configuration | card | ranks | drafting | the recorder | the replay |
| --- | --- | --- | --- | --- | --- |
| `glm53-fp8-b300-tp8-mtp5` (GLM-5.3, FP8) | B300 | 8 | MTP, 5 tokens | exists | exists |

A new configuration supplies: a table in `supported.toml` (card, mode, build, checkpoint, engine, environment), its
kernels' rows in `kernels/dispatch.py` (a row over a run of operations is a fusion) and its model class in
`model/architectures.py`; a new layer kind, its program in `compiler/programs.py` and its walker in `model/weights.py`;
a new drafting method, its drafter in `compiler/programs.py`; a new vLLM build, its API in
`recorder/builds/` (a class, often a subclass of its family's, and its `BUILDS` row) and its hook sites. The same
entries from outside the package: `DEFAULT.with_(...)` passed to `Adapter`.
Fixed for every configuration: the interface, the advice's record format and the circuit format.

## Interfaces

- From the workload: the checkpoint directory, the store directory and the requests vLLM serves.
- From the configuration: one name of `supported.toml`; nothing has a default.
- It gives, to the prover only: the compiler's digest, the advice's cap in bits and the registered weights' regions;
  then each epoch's advice, its circuit and the values of each block asked for (`Epoch.materialize_io`).

## Try it

~~~sh
uv run pytest tests/adapters/vllm/test_e2e.py
~~~

One epoch end to end on a simulated vLLM: recorded, compiled and replayed at both levels, with no GPU.
