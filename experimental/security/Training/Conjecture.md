# Can a cheap decoder cover almost all the weights of an efficient learner?

[Lean statement and both directions](Frontier.lean#L71) · [Arrow](Reconstruction.lean#L20) · [Coverage](Weights.lean#L46) · [Security interface](../Models/Training.lean)

This is the weights-only experiment. [Training calibration](../../../calibration/learning/README.md#training-calibration)
explains the separate all-operand bound and the origin of the task thresholds.

**Open trial conjecture for enwik8-v1.** Fix a study before testing candidates.
Let R be full AdamW for 16 continuation updates at learning rate 0.0003.
Let L(C) count the Boolean gates implementing forward weight projection MACs
during continuation. Set H = floor(L(R)/16). Write |C| for all computed
Boolean gates of the continuation, including any work to produce the final model.

**Blue.** Every passing C with 4|C| < 5|R| satisfies

    X ↛[64,000,000 gates, 1,048,576 bits] weights(S)

for every set S of whole projection MACs leaving at most H of those gates
uncovered. One fixed gate basis is implicit here. Lean names it in the arrow.

**Red.** Exhibit one passing C strictly below that floor, one such S and one
decoder satisfying the positive arrow. The decoder must return the weight
bits actually used by those MACs on every allowed input. Advice can vary.
Wiring and S cannot. No minimization or proof about other subsets is required.

## Notation in Lean

Open `Verity.Learning`. Here `X : W → I → Bool` and `Y : W → O → Bool`
are indexed bits of the input and requested values. With the decoder basis
`eval` fixed, the comparison has one meaning throughout.

| Lean | Meaning |
|---|---|
| `X ⟶[eval, c, k] Y` | One decoder, at most c gates and k additional bits |
| `X ↛[eval, c, k] Y` | No such decoder |
| `X ⟶[eval, ∞, 0] Y` | Some finite decoder with no advice. Equal X therefore forces equal Y. |

Use the arrows for bounds and witnesses. Use Core’s K only when the minimum
bit count itself enters a calculation. For finite output vectors and free
constants, `arrow_iff_K` proves the equivalence. `arrow_fixedBy` connects
the third row to Core’s causality relation.

## What is fixed

* **Task.** Continue the width-256 six-block decoder after 2,048 updates.
  Use the [enwik8-v1 protocol](../../../calibration/learning/PROTOCOL.md#matched-reference-frontier-enwik8-v1).
  The target is a 10% gain in equivalent pre-training compute. Each of ten
  estimates (two methods, each with all four reference seeds or one omitted)
  requires seven hits in eight starts. A missing threshold gives no hit.
  Use the more conservative integer cutoff when converting to micro-bpb.
  Failure to establish a pass need not establish a miss.
* **Causality.** X contains the initial checkpoint including its initial BF16
  projection views, allowed training text and predetermined randomness.
  The learner has no evaluation inputs. Constants are free. Lock the admissible
  program family, starts protocol and score function independently of the
  evaluation outcomes. The decoder works over all allowed starts and text,
  including inputs beyond the eight scored starts. This study assumes no
  pretrained answer hidden in program constants. Its scope does not support a
  claim about arbitrary nonuniform circuits on one public corpus.
* **Materialization.** Annotate every executed forward linear projection,
  including the tied output head, adapters and extra projections. Count their
  implementing gates once. Attention between activations, backward work,
  optimizer and final merging contribute to |C| only. The same final predictor
  format and scoring convention apply to every program.
* **Complexity.** The 25% premium, one forward pass of exceptions, 64M gates
  and 128 KiB of advice are proposed stress points. The last budget holds one
  256 by 256 BF16 matrix. None is a fitted constant. Check R succeeds before
  interpreting a slowdown. R supplies an upper bound on ordinary cost.

## Why absolute coverage

Adding d frozen projection gates increases both L and the mass covered by
the free decoder by d. The difference stays fixed. A percentage alone
can improve. When L > H, the [equivalence](Weights.lean#L56) recovers
the existing Φ₃ with share (L − H)/L. At L ≤ H even an empty selection
qualifies. Such a successful cheap learner would be a valid counterexample.

## What Lean establishes

Enwik8.Study.conjecture instantiates Learning.lowerBound. Theorems blue_iff
and red_iff give the two statements above. The K comparison includes both
constants as free wires. The program family, physical gate basis, faithful
annotation, loss and frontier thresholds are supplied to Study. Lean does
not certify them. To use lowerBound.sound, Core still needs evidence that
the same candidate satisfies `recoverable`, with the accounting exceptions bounded.
The [offline screen](../../../calibration/learning/learning/conjectures/coverage.py)
uses matrix MACs. For plain LoRA, [compare-cost](../../../calibration/learning/PROTOCOL.md#compare-cost-without-pricing-every-operation)
can instead compare partially priced circuits. Study.red_of_shared_cost
proves that a strict saving on the priced part suffices when the other
operations meet the ratio component by component. This assumes the same
nonnegative prices and faithful decompositions of both circuits.
