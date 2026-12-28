# JAX → Verity

Trace a fixed-shape JAX function once. Inspect its tensor dependencies or lower it
to a [Verity Program](../../verity/circuits/README.md). The frontend has no Torch
dependency. Install from the repository root with Python 3.12. The shared arithmetic
library locates hardware definitions relative to its source checkout.

~~~sh
uv venv --no-project --python 3.12 .venv-jax
. .venv-jax/bin/activate
uv pip install --no-sources editables -e . -e ./library/circuits -e ./library/ml -e './integrations/jax[training]'
PYTHONPATH=calibration/learning python -m unittest discover -s tests/integrations/jax
~~~

~~~python
import jax
import jax.numpy as jnp
from verity_jax import analyze, derive, trace
from verity.circuits import codec, count


def repeat(w, batches):
    return jax.lax.scan(lambda w, x: (w + x @ w, w), w, batches)


w = jax.ShapeDtypeStruct((2, 2), jnp.float32)
xs = jax.ShapeDtypeStruct((100_000, 2, 2), jnp.float32)
graph = trace(repeat, w, xs)
assert analyze(graph)["summary"]["macs"] == 800_000
program = derive(graph, theta=[0])
print(count.count(program)[codec.descriptor_id(program.root)].gates)
~~~

- `trace` returns a closed Jaxpr. Keep weights, data, randomness and masks explicit.
  Inputs and outputs follow JAX pytree leaf order. The circuit flattens each array
  in row-major order. `theta` indexes flattened input arrays, starting at zero.
- `analyze` records each static site once. Nested bodies connect to the enclosing
  site by argument and result order. A scan takes shared inputs, carry and sequence
  slices in that order. Each output carry feeds the next iteration. Counts include
  repetition. `macs` counts classical contractions in `dot_general`. A Jaxpr
  site count says nothing about the number of Boolean gates.
- `glue(report, *value_ids)` follows tensor operands back through JIT calls and
  stops at inputs, scan boundaries and matrix products. To inspect a scan, query
  IDs in its body. Literals appear as null edges. The report omits literal values.
- `derive` supports nonempty FP32 arrays, int32 indices and Boolean predicates. It translates forward and reverse scans with
  carry, nested JIT calls, common views, batched contractions, sum and max
  reductions and selected arithmetic. In-bounds row gathers and their
  scatter-add transposes use a scan over keys or tokens. Repeated indices
  accumulate in token order. Callers must ensure indices are in range.
  Unsupported layouts, effects and captured arrays are rejected. Large transposes and broadcasts can use batches of wire-only functions.
  Long dots use the same sequential FP32 FMA in a scan. Argmax requires
  NaN-free logits. Generating long index arrays uses a counted int32 scan.

The [lowering](verity_jax/lower.py) reuses Verity references, batches, scans and
registered arithmetic. Matrix products use the shared sequential fused FP32 dot.
Reductions fold in index order. Counts describe this reference arithmetic. XLA
may reassociate reductions, fuse arithmetic or use other transcendental functions.
Check numerical agreement separately. A successful translation gives no hardware
correspondence guarantee.

See [training calibration](../../calibration/learning/learning/experiments/README.md#inspect-a-learning-algorithm)
for complete learning examples.
