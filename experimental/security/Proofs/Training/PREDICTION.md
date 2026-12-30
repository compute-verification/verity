# What must a learner export by the deadline?

This is the export argument for the [finite prediction example](TRAINING.md).
See [Security](../../README.md#what-counts-as-training) for the general task and the enwik8 conjecture.

Work backward from what the learner exports by the deadline. The actual circuit C and the declaration Ĉ may both change with the inputs. Use the same evaluated trace τ, exported bits y, store and evidence in every argument. The learner never has to run our reference code.

[The complete numerical implication in Lean](../../../evidence/Proofs/Examples/Exclusion.lean) uses two properties. One bounds the work needed to reproduce y given some declared results. The other bounds how much the receiver can distinguish while supplying the memory replies and the predictor. These are sufficient conditions for this proof. Other tasks may need different conditions.

## What each protocol contributes

| Source | Minimum used in this argument | Where it enters |
|---|---|---|
| Registration and declaration | At fixed store, at most 2ʳ joint choices of description, selected values’ positions and registered input values. Include any extra choices that affect the explanation. | [from_policy](../../../evidence/Proofs/Training/Transfer.lean) |
| Policy | For a fixed choice, n blocks with at most k external bits per block give at most 2^(kn) possible bundles of selected computed values. Lean derives this from the policy checker. | [declared](../Accounting/Declared.lean) |
| SPOT | On the covered trials, the set M of incorrect blocks loses at most h units of the work guarantee. The application defines the score and justifies this implication. | [from_work](../../../evidence/Proofs/Training/Bounds.lean) |
| Compute accounting | Relate the credited values to actual work. One sufficient premise matches distinguishable values to fixed computed gates across the comparison family. | [compute](../Accounting/Compute/Block.lean) |
| Task-specific recovery | Given that score bound, y can be reconstructed from the raw inputs and the selected values using at most u+h one-bit gates. The same comparison circuit works across the covered datasets at a fixed store. | [fits](../Accounting/Compute/Conditional.lean) |
| Network | Bound the distinct histories visible by the deadline. Include all other information that can affect the replies or model, including retained state, timing, control and other paths. | [channels](../../../evidence/Proofs/Accounting/Receiver.lean) and [from_communication](../../../evidence/Proofs/Training/Bounds.lean) |
| PoUS and PoUB | Identify facts about the same store from that history. Bound the ambiguity remaining after both facts together. Given the store, the history must also determine the predictor. | [receipt_record](../../../evidence/Proofs/Training/Receipt.lean) and [final_record](../../../evidence/Proofs/Training/Joint.lean) |

The policy caps each block at c operations. Charging a full c units per block requires a separate pricing premise. Likewise, a bound on the number of incorrect blocks needs a conversion into lost work. Sampling, commitments, Flock and recursion matter here through the facts and error counts they justify. They earn no additional resource credit.

## A task with a provable cost

In the [finite task](TRAINING.md), the two halves of the data are independent d-bit strings. Their XOR is the desired linear model. Correctly predicting more than 75% of the test queries uniquely determines this answer. Each free input to the comparison circuit may be any fixed function of one half. Producing the exported linear weights is charged to training. If the predictor can retain the whole dataset and compute later, [a perfect predictor](../../../evidence/Proofs/Examples/Controls.lean) can defer that work.

Write g = u+h for residual gates, b = r+kn for useful bits, m for the log₂ bound on the common record, and a for the remaining store ambiguity in bits. The store has 64 independent bits. For joint success and acceptance on more than half the original trials plus the larger of the two exception fractions, [Lean proves](../../../evidence/Proofs/Training/Transfer.lean)

    d ≤ g + b                  64 + d ≤ m + a

The first inequality uses a linear export. The information argument also works for nonlinear predictors. These are simultaneous requirements. Adding compute and information savings would give double credit for the same limitation.

**Changing Ĉ and changing the comparison circuit are different.** The first is charged in the prior. If s additional bits can choose the comparison circuit, [the counting argument](../../../evidence/Proofs/Training/Efficiency.lean) gives d ≤ g + b + 2s. [Two output bits](../../../evidence/Proofs/Examples/Choice.lean) show why a single bit of control can matter more than a single data bit. With labels x and z, choose the branch i = x₁ XOR z₀. One half can now produce x₀ XOR x₁ XOR i and the other can produce z₀ XOR z₁ XOR i. Together those are the target. This uses free preprocessing within each half.

**At the deadline**, the two fixed reads of bytes 1 and 6 and the opening of bytes 4 through 7 leave three unknown bytes, so a = 24 suffices. Earlier, the two reads plus a correct receipt admit a 32-bit correction. The earlier theorem requires the predictor already determined given the store, and both possible opening challenges answerable from one pre-query history. The fixed reference schedule alone gives no such guarantee. Apply the two bounds separately.

## How the price changes with the policy

[The general price inequality](../../../evidence/scaling.lean) allows any fraction f = p/q of budget B for unrestricted gates. Assume u ≤ fB, each of the n blocks consumes c units so u+cn ≤ B, and k ≤ c. With c and q positive, the compute requirement for a majority of successful covered trials implies

    d ≤ B × (f + (1−f)k/c) + h + r + 2s.

Each unit of unrestricted budget can contribute a gate. The rest can contribute at most k useful bits per c units. For f = 5%, c = 16 and k = 2, the coefficient is 27/160. Without slack, B must reach at least 160d/27. At these settings the two floor operations together cost less than three bits of capacity. The bound concerns this task and pricing assumption. Any unused capacity that can be spent freely belongs in u.

Run `bash check.sh --proofs` to include the supplemental price calculation in `evidence/scaling.lean`.

## Two checked examples

[Sharp costs in a relaxation](../../../evidence/Proofs/Examples/Price.lean). Take d = 64, h = r = 0. A budget B buys floor(B/20) unrestricted gates and one two-bit result per whole 16 units left over. At B = 386 the sum is 19 + 44 = 63. At B = 387 the learner can receive 46 exact answer bits and compute the other 18 XORs. A record with the five required bytes and the 64 weights costs 104 bits. Lean proves the two lower bounds and constructs one learner meeting both. The ordinary optimum is 64 gates. The ratio 387/64 applies only to this pricing rule and this generous supply of declared answers.

[An exclusion with errors](../../../evidence/Proofs/Examples/Exclusion.lean). Take d = 184, price at most 1,024, and accuracy at least 87.5%. Assume 51 residual gates, one additional gate for a lost position, two bits of prior choice, and 60 blocks with k = 2. The compute bound alone gives at most 1/32 successful covered trials as a fraction of all trials. The one-period channel allows at most 202 bits. Give the receiver eight more bits. The final replies leave 24 bits of ambiguity. Thus the information bound gives 2^(210+24−64−184) = 1/16,384. Use the smaller bound after adding each argument’s own exceptions. No independence is needed.

With at most 1/65,536 of all trials missed by each argument, the joint verdict, price and accuracy rate is at most 5/65,536. To rule out membership in 𝒞₋ regardless of verdict, also bound cheap successful trials with verdict zero. Allow another 1/65,536 for those and the total is at most **6/65,536**. Without the refusal premise the joint result still holds. [The general exclusion](../../../evidence/Proofs/Training/Efficiency.lean) keeps those counts explicit.

## What remains conditional

The example takes the actual exported gates from τ. It assumes uniform recovery of the export, the score bound from sampling, the prior and price budgets, the receiver premises and the exception counts. The [adaptive theorem](../../../evidence/Proofs/Training/Adaptive.lean) assumes joint constraints and bounds the extra information available to the receiver. A theorem about learning language models also needs a task-specific complexity or accuracy bound. None of the numerical inputs above are estimates for deployed systems.
