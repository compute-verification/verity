# What a training experiment would let Verity conclude

Empirical notes · [Lean statement](Training/Frontier.lean) · [Two MACs](CIRCUIT.md) · [Proofs of the example](Examples/Weights.lean)

Fix a learning task T, including its starting information θ, data family, success criterion and evaluation budget. Use the same convention for randomness and preprocessing in every candidate. Let C be the actual Boolean computation and τ its gate values. Let D be the declaration. Size |C| counts all computed gates, including work outside matrix multiplication.

**The only empirical input is a proposed lower bound G on the cost of successful learners satisfying a structural constraint φ.**

    T(C)  and  φ(C)    ⇒    |C| ≥ G

Training can equivalently say that every successful learner of size at most B must violate φ when G = B + 1. One smaller successful learner with a witness for φ refutes the proposal. Finding a learner gives an upper bound on the minimum. An empty class satisfies every lower bound. Record feasible examples separately.

The [generic argument](Training/Frontier.lean) accepts any such constraint. Verity must show that the joint evidence implies φ for this same learner. For a budget B < G, the prohibited class 𝒞₋ consists of successful learners of size at most B. Every trial with ⟨P,V⟩ = 1 for such a learner must then have at least one failed claim. Lean bounds the number of these trials by the sum of the per-claim exception counts, on the original list of trials, including refusals. No independence is needed. This bounds the joint event. It leaves open what happens on refusal.

## Working constraint · Φ₃

Take a fixed identification of classical multiply-accumulates (MACs). Let L > 0 count gates implementing them. A set A selects entire MACs. Its mass a(A) counts those gates once. W(A) is the tuple of weight bits they use. Repeated uses can share one recovered wire.

K_g is the least number of extra bits a single decoder needs to reconstruct those values with at most g Boolean gates. The decoder gets θ, raw data and constants. Advice bits may vary by input. The decoder wiring, operand locations and selected uses stay fixed across the input family.

    Φ₃(C; g, α) = min over A with a(A) ≥ αL of K_g(W(A) | θ, data)
    φ(C) means Φ₃(C; g, α) ≤ b, for a fixed 0 < α ≤ 1.

[Lean uses a witness](Training/Weights.lean) for the inequality, so no one has to find the optimal decoder. The empirical direction matters. If Training predicts that cheap successful learning requires Φ₃ ≥ F, Verity needs b < F. Equality leaves the boundary open. A fitted mean or an average over popular algorithms cannot play the role of that lower bound.

## How accounting can imply φ

[Block reconstruction](Training/Reconstruction.lean) gives the shared step. Each policy block of D has at most c computed gates and at most k distinct charged inputs. Registered inputs must agree with fixed free inputs. Copy the gates in t selected blocks, feed their external bits as advice and read out the desired positions. This gives at most tc operations and tk extra bits. Only the selected blocks need correct equations. One still pays for incoming bits from incorrect blocks.

| Evidence about C and D | Consequence for the learner |
|---|---|
| **Selected operands.** At most r disjoint batches of whole MACs cover at least L − h MAC gates. In each batch every weight bit agrees with a position inside or feeding at most t correct blocks in total. | One batch covers at least (L − h)/r gates. Thus Φ₃(C; tc, α) ≤ tk for every positive α ≤ (L − h)/(rL). [Proof](Training/Weights.lean) |
| **Actual work credits.** Each remaining credit has a fixed computed source in C, with distinct credited values distinguishable across the family. Its value is available from the selected t correct blocks. All raw inputs of C are free or constant. At most u operations remain uncredited. | Recover the credited bits, then supply one extra bit for each remaining computed gate. This recovers the entire τ with tc gates and tk + u bits. Projecting to weights gives Φ₃(C; tc, 1) ≤ tk + u. [Proof](Training/Recovery.lean) |

The second route uses [PoUW.residual](Accounting/Compute/Replay.lean). More generally, [reconstruct.via](Training/Recovery.lean) only requires one comparison circuit recovering the same actual trace within u gates from the priced declared bits, constants and free inputs. [Two exact examples](WORK.md) show why the input family matters. PoUW supplies a conditional relation about work. SPOT and the block prerequisites justify which credits survive the set M of incorrect blocks. Removing a credit once accounts for all its failed prerequisites. A count of incorrect blocks alone gives neither h nor u. Neither route requires PoUW to recognize training, registration or weights.

Both routes require their evidence to hold **across the learner’s input family**. Distinguish this from variation over verifier salts on fixed data. A different circuit or matching chosen after seeing each dataset can encode the answer. Even one XOR becomes a constant on a single fixed input. A construction needs a uniform correspondence or must pay for the varying choices. For a program with input-dependent unrollings, a common circuit and a bound on its cost remain to be justified. [An alternative learner](Training/Frontier.lean) can transfer a bound with overhead e if it preserves task success and costs at most |C| + e. Then the required gap is B + e < G.

## Two checks before fitting a curve

[Lean proves both tests](evidence/thresholds.lean). A candidate satisfying either test meets φ without any help from Verity.

1. If g ≥ |C| and all original inputs are available, use C as the decoder. Even b = 0 works. In particular, if g ≥ B this constraint cannot distinguish any two such learners within budget B.
2. If any eligible set of MACs reads at most b distinct weight bits, put those bits directly in the advice. Even g = 0 works. Count reused bits once.

A successful learner below the proposed cost floor in either case refutes the empirical premise. Passing both checks only rules out these two trivial explanations.

## Where to try to break it

* **Coverage.** In [the checked example](Examples/Weights.lean), half the MAC work uses a frozen weight. Without recomputation, the cheapest half needs zero extra bits and the full set needs one. A single XOR makes both free. Measure several shares on both sides of the frozen fraction. Include cheap extra MACs in the adversarial search and charge their full cost.
* **Loose accounting.** The same example yields b = 1 by direct operand matching and b = 5 by recovering the entire trace, both at g = 1. The exact minimum is zero there. The trace bound can be valid and still be too loose to discriminate.
* **Scope.** MAC assignments must be comparable across candidates. Lean checks disjoint computed gates and actual source uses. Identifying all relevant MACs, the role of each operand, and comparable costs for fused or shared operations remains a study assumption. The weights-only result has no automatic force for algorithms outside that class. The full-trace route also permits projections to activations and accumulators.
* **Scale.** Match the same task, prior, gate basis and input convention when varying the constraint. A successful baseline of cost U and a conjectured constrained floor G give a conditional ratio of at least G/U when the ordinary optimum is positive. Physical slowdown needs its own translation from gates to time and hardware. Communication and storage can add separate restrictions on the same candidate. There is no additive slowdown claim here.

The symbolic results establish how to use a surviving hypothesis. The production protocol correspondence, error estimates and learning floor are open. The [finite prediction example](PREDICTION.md) supplies a separate task with a proved cost bound.
