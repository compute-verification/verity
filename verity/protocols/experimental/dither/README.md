# Dither

Dither is PoUW's no-fold design, being tried: it credits the noised segments of a served model's int8 matrix
products, from running sums committed under hiding leaves while each call runs and live coins that pick which the
prover proves. No configuration lists it and it has no verifier; `PROTOCOL.md` is its specification while experimental.

The guarantee: `Pouw.Guarantees.Dither.WorkSound` (`security/Definitions/Pouw/Guarantees/Dither.lean`).

Not yet: a verifier (its protocol id, `verity/pouw/dither/v0`, is a placeholder), the kernels of its two blocks, and a guarantee that states v3.2's proof block.

## Pieces

| piece | what it is | where |
| --- | --- | --- |
| the scheme | Dither as a resource scheme, registered as `dither`: its two blocks, their cost, its log's order and its charges | `scheme.py` |
| the prover | the served unit's Definitions, a call's committed layout and the CPU reference its kernels are checked against | `prover/dither.py` |
| its tile entry points | Dither as a `PoUWScheme` on the CPU reference | `prover/pouw_scheme.py` |
| the Lean verifier | none | |
| the auditor's device | none of its own | |
| its circuits | `PouwDitherBlock_v1`, `PouwDitherLast_v1` | `prover/dither.py`, `prover/dither.circuit-check.py` |
| its device code | H1's units kernels and the served linear, with their front ends | `prover/kernels/`, `prover/h1r.py`, `prover/j10r_ws.py` |

## What varies

| implementation | CPU reference | H1's units kernels | v3.2's block kernels |
| --- | --- | --- | --- |
| Dither v3.2 | exists | exists | never written |

A new implementation supplies: the blocks' kernels for one GPU architecture, held to the CPU reference on sampled
output cells.
Fixed for every implementation: the committed layout, the two Definitions and the scheme's declaration.

## Interfaces

- From the workload: each call's int8 activations and the registered weights, with the operand root and the seeds.
- From `run`: nothing yet; no configuration lists it.
- It gives: a block's cost in multiply-adds (`scheme.py`) and a tile's checked values (`prover/pouw_scheme.py`).

## Try it

~~~sh
uv run pytest -q tests/verity/protocols/experimental/dither/test_scheme.py tests/verity/protocols/experimental/dither/test_pouw_scheme.py
~~~

It needs no GPU: `19 passed`, over the scheme's declaration and the tile entry points on the CPU reference.
