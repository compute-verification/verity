# op_circuits

The circuits of what GPU routines compute: a GEMM, an RMSNorm, attention, MoE routing, sampling, each as a Definition
over `verity.circuits`' primitives, gate for gate what the routine computes on the GPU.

~~~py
from verity.circuits import Program, bind
from op_circuits.registry import catalog

REGISTRY, errors = catalog.load()                                  # every registered Definition; errors == []
rms = bind(REGISTRY.defs["RMSNormTriton_v1"], N=64, EPS=1e-05)
Program(rms).gates                                                 # 1286
~~~

No verifier reads this package. Its Definitions are registered information; that they compute what the engine computes
is completeness, which the tests under `tests/library/circuits/` hold.

## Layout

| part | what it holds |
| --- | --- |
| `op_circuits/registry/` | one module per routine family: its Definitions `Name_vN`, their Boolean versions, sidecars and pins |
| `op_circuits/numerics/` | fast evaluators that reproduce a Definition's values |
| `op_circuits/evidence.py` | the captures each Definition's conformance cites |

[`op_circuits/README.md`](op_circuits/README.md) has the registry's conventions and how to add a Definition.
A new or changed Definition passes `uv run circuit-check`, with its report in the pull request.
