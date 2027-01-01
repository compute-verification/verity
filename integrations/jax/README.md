# JAX → Verity

Trace a fixed-shape JAX function once. Inspect its tensor dependencies or translate it
to a [Verity program](../../experimental/verity/circuits/README.md). The frontend has no Torch
dependency. Install from the repository root with Python 3.12. The tests run the translated
programs in Lean.

~~~sh
uv venv --no-project --python 3.12 .venv-jax
. .venv-jax/bin/activate
uv pip install --no-sources editables -e . -e ./library/circuits -e ./library/ml -e ./integrations/program -e './integrations/jax[training]'
(cd experimental && lake build program-values)
PYTHONPATH=calibration/learning python -m unittest discover -s tests/integrations/jax
~~~

~~~python
import jax
import jax.numpy as jnp
from verity_jax import analyze, derive, trace
from verity_program.count import measure, price
from verity_program.frontend import write


def repeat(w, batches):
    return jax.lax.scan(lambda w, x: (w + x @ w, w), w, batches)


w = jax.ShapeDtypeStruct((2, 2), jnp.float32)
xs = jax.ShapeDtypeStruct((100_000, 2, 2), jnp.float32)
graph = trace(repeat, w, xs)
assert analyze(graph)["summary"]["macs"] == 800_000
family, defs = derive(graph)
gates, calls = measure(family, defs)
print(sum(price(gates).values()), len(write(family, defs)))
~~~

A period of training is a [`Training`](verity_jax/training.py): one step, compiled by XLA and run as often as its program
says. [`accounting.py`](verity_jax/accounting.py) exchanges its matrix products, forward and backward, for forced ones.
The accounted kernels have to be calls XLA does not compile, because it changes their rounding.

- `trace` returns a closed Jaxpr. Keep weights, data, randomness and masks explicit.
  Inputs and outputs follow JAX pytree leaf order. The program takes them as one list,
  each array in row-major order.
- `analyze` records each static site once. Nested bodies connect to the enclosing
  site by argument and result order. A scan takes shared inputs, carry and sequence
  slices in that order. Each output carry feeds the next iteration. Counts include
  repetition. `macs` counts classical contractions in `dot_general`. A Jaxpr
  site count says nothing about the number of Boolean gates.
- `glue(report, *value_ids)` follows tensor operands back through JIT calls and
  stops at inputs, scan boundaries and matrix products. To inspect a scan, query
  IDs in its body. Literals appear as null edges. The report omits literal values.
- `derive` supports nonempty FP32 arrays, int32 indices and Boolean predicates. It translates
  forward and reverse scans with carry, nested JIT calls, views, batched contractions, sum and
  max reductions and selected arithmetic. In-bounds row gathers and their scatter-add
  transposes loop over keys or tokens. Repeated indices accumulate in token order. Callers
  must ensure indices are in range. Unsupported layouts, effects and captured arrays are
  rejected. Argmax requires NaN-free logits.
- `measure` counts each gate from the definitions, for the whole program and for the calls of
  each name. A loop is never expanded. `price` turns gates into two-input Boolean gates.

The [translation](verity_jax/lower.py) states one order for every operation. Views become
wiring. A JAX scan stays a loop, so a program's size does not depend on the size of its arrays
or on the number of its layers. Matrix products use sequential fused FP32 dots. Reductions fold
in index order. XLA may reassociate reductions, fuse arithmetic or use other transcendental
functions. Check numerical agreement separately. A successful translation gives no hardware
correspondence guarantee.

The [writer, gates and prices](../program/verity_program) are shared with the
[vLLM translation](../../experimental/evidence/serving/README.md).

See [training calibration](../../calibration/learning/learning/experiments/README.md#inspect-a-learning-algorithm)
for complete learning examples.
