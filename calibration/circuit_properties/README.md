# Circuit properties

The slowdown calculator prices training run inside inference blocks from a few numbers about a circuit: how many
products it counts, how many of them one value feeds, how many feed one output, and how many gates the smallest
product takes. It derives those numbers from a model's matrix shapes. This benchmark measures them exactly, on the
Boolean circuit itself, and sets the two side by side.

Each property is defined for any circuit of gates, once you say which of its named calls hold the counted products. The
circuits measured here are one matrix product and one forward layer of each configuration, saved as programs in
[`library/programs/kernels`](../../library/programs/README.md). No training step is measured here.

## Try it

    uv run verity bench circuit_properties [--models NAME,...] [--out DIR]

It needs only a CPU. For each circuit it prints one JSON line: its gates, its counted products, s_×, a_out and a_in,
and whether each agrees with the slowdown calculator's. A layer of 10^9 to 10^12 gates measures in seconds, because a loop's
body is read once. With `--out DIR` it writes `DIR/properties.json`, and for a run of every configuration or of one, the
metric's point, which it prints last: for one, `partial`, with that configuration's `model`.

In Python, with `integrations/program` on the path:

```python
from circuit_properties.references import GEMM_PRODUCTS
from verity_program import kernels
from verity_program.products import measure

measure(*kernels.load("qwen25-1b5"), GEMM_PRODUCTS)   # products 46792704, s_x 681, a_out 17920, a_in 1536
```

## The properties

| Property | What it is |
| --- | --- |
| \|𝒥\| | the counted products |
| s_× | the fewest gates in any one product's subcircuit |
| a_out | the most counted products any one gate's value feeds |
| a_in | the fewest counted products that feed one output, over the outputs some product feeds |
| split | the products with gates on both sides of a cut, between the circuit's own steps or at half its gates |

An input isn't a gate, and each constant is one gate. A constant isn't counted in a_out.
