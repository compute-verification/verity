# op_circuits

The circuits of what GPU routines compute: each kernel a served model runs (a GEMM, an RMSNorm, attention, MoE routing,
sampling, a training step's optimizer) as a composite Definition over `verity.circuits.ops` and `verity.circuits.silicon`,
gate for gate what it computes on the GPU, with its Boolean version and the fast evaluators that reproduce it.

The guarantee: none; no verifier reads this package. Its Definitions are registered information, and that they compute what
the engine computes is completeness, held by its tests.

Not yet: the package's own README (`op_circuits/README.md`) is in the adapter's older form.

## Pieces

| piece | what it is | where |
| --- | --- | --- |
| the registry | one module per kernel family, its Definitions `Name_vN` and their Boolean versions | `op_circuits/registry/` |
| the catalog loader | imports every registry module, `(REGISTRY, errors)` | `op_circuits/registry/catalog.py` |
| sidecars and pins | each module's circuit-check bindings and lowering pins | `op_circuits/registry/*.circuit-check.*` |
| fast evaluators | numpy row kernels, twins and C++ models, registered against the Definition ids | `op_circuits/numerics/` |
| evidence | the capture and probe ids conformance texts cite | `op_circuits/evidence.py`, `op_circuits/evidence_runs/` |

## What varies

| implementation | number format | GPU architecture |
| --- | --- | --- |
| a registry module | BF16, FP8, INT8, FP32 words, or bits | the card its kernel was captured on |

A new implementation supplies: a registry module, its sidecar and pins, and its tests under `tests/library/circuits/`.
Fixed for every implementation: the circuit language and its primitives (`verity.circuits`).

## Interfaces

- From `verity`: the circuit language, `verity.circuits.ops` and `verity.circuits.silicon`.
- It gives: Definitions by id through `op_circuits.registry.catalog.load()`, to the torch adapter and the vLLM adapter,
  which build served circuits from them; nothing under `verity/` imports it.

## Try it

~~~sh
uv run python -c "from op_circuits.registry import catalog; print(len(catalog.load()[0].defs))"
~~~

The number of registered Definitions, with no import error.
