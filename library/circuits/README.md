# operations

The circuits of what GPU routines compute. A matmul, an RMSNorm, flash attention, a top-k, a sampler: each is a
Definition over `verity.circuits`, gate for gate what the routine computes on the GPU.

~~~py
from verity.circuits import Program, bind
from operations.norm.rmsnorm import RmsNorm

norm = bind(RmsNorm, width=16, routine="cuda_scalar", block=16, warps=None, residual="add")
Program(norm).gates
~~~

No verifier reads this package. Its Definitions are registered information; that they compute what an engine computes
is completeness, which the tests under `tests/library/circuits/` hold.

## Layout

One file per mathematical operation, never per consumer: `operations/<area>/<operation>.py`.

| file | what it holds |
| --- | --- |
| `<operation>.py` | the Definitions `Name_v1{statics}` and `launch`, which picks the statics a served routine runs with |
| `<operation>_backward.py` | the operation's backward pass, beside its forward |
| `<operation>_reference.py` | the same function in numpy, which the tests hold the Definition to |
| `<operation>_words.py` | the operation on machine words, where a reader evaluates words instead of bits |
| `<operation>.circuit-check.py` | the sidecar: the bindings `circuit-check` lowers |
| `<operation>.circuit-check.json` | the pins: each binding's `and` count and gate digest |

The areas are `activation`, `attention`, `collective`, `linear`, `loss`, `math`, `moe`, `norm`, `optimizer`,
`position`, `quant`, `sample` and `select`; an operation with no area (`embedding`, `softmax`, `pointwise`) sits at
the top. `math/` holds the scalar routines every operation shares. `operations.catalog.load()` imports every module,
so each registers its Definitions.

## Add an operation

1. Write `operations/<area>/<operation>.py`: its Definitions, named for the mathematics, and `launch` if a serving
   system chooses among routines.
2. Write `<operation>_reference.py` in numpy, and a test in `tests/library/circuits/` that holds the Definition to it
   at the smallest size that runs its code.
3. Write the sidecar with one binding per code path, then pin it:

~~~text
uv run circuit-check --update-pins library/circuits/operations/<area>/<operation>.circuit-check.py
~~~

## Same gates

A change that is not meant to change a circuit must leave its gates alone. A pin records, for one binding, the number
of AND gates and a digest of the lowered Boolean circuit. Names never enter the digest, so a rename keeps every pin
and anything else that moves one has changed the circuit.

~~~text
uv run circuit-check library/circuits/operations/<area>/<operation>.circuit-check.py
~~~

It lowers each binding and fails on a pin that moved. `--update-pins` is for a new binding or a change that is meant
to change the gates, with the report in the pull request.
