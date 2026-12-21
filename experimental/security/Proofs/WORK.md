# What can PoUW tell us about the actual circuit?

Fix a family X of runs. For the salt experiment, fix the input, initial state and wiring, then vary the salt in X. Let zᵢ(w) be bit i of the ordered tuple required by the declared circuit Ĉ and its claimed trace τ̂ on run w, and τ(g) the bit on actual gate g in that run. Include the salt and other available inputs in the comparison model. The following claims answer different questions.

## 1. Did the bits occur where required?

For each required position i, the actual source at that position must exist and carry zᵢ(w). [PoUW.Materialized](../Definitions/Protocols/PoUW.lean) expresses this for a single run. The construction must identify the positions independently of the bit values. Choosing between a constant zero and a constant one after seeing the answer would be vacuous.

For a hash H(σ,z), use the ordered data inputs of the actual query, with its identity and deadline justified. A matching digest alone does not locate those inputs in C. The compute notes analyze a single terminal random oracle query under explicit restrictions on help, access and declaration choices. The production proof that connects a Pearl+ verdict to actual query inputs remains open.

In the transparent reference, each of 16 frames contains eight value bits followed by eight blinding bits. [Requirements.materialized](Accounting/Enforced.lean) takes positions 0–7 of the actual deliveries at ticks start + 2j. [Port.already_inputs](Examples/Realized.lean) proves these 128 functions can all be primary inputs. This relation alone gives no positive lower bound on fresh work.

## 2. Do the same gates compute the required functions?

[PoUW.Matches](../Definitions/Protocols/PoUW.lean) states the functional correspondence for selected positions J and eligible actual gates S.

    ∀ i ∈ J, ∃ g ∈ S, ∀ w ∈ X, τ_g(w) = zᵢ(w).

The gate is chosen before varying w. Fixed source locations and materialization throughout a nonempty X suffice. The converse need not identify the gate that supplied a particular message. To credit a computed gate, locate one explicitly or show that every primary input differs somewhere. For each pair of positions, a run where the bits differ forces different sources. [Matches.assign](../Definitions/Protocols/PoUW.lean) makes this choice once, across all blocks and periods under consideration.

## 3. What did producing the whole tuple cost?

On one fixed circuit, select a block S containing the producers. Supply the values entering S from the stated inputs R by fixed wires. If its designated outputs supply z throughout X, then

    R ⟶[eval, X, c, 0] z   where c counts the computed gates in S.

[Accounting.producers](Accounting/Compute/Block.lean) constructs this circuit by keeping S and replacing incoming dependencies with inputs. [Accounting.work_lower_bound](Accounting/Compute/Block.lean) transfers an independently established lower bound on c to actual work in S. Changing the allowed inputs changes the claim. In particular, if R already supplies z, a zero-cost projection suffices.

The price is joint. [SharedWork.tuple_cost](Examples/SharedWork.lean) proves the minimum for eight nominated positions is exactly two Boolean gates. All four positions in each period share one XOR. Adding eight independent costs would overcount by a factor of four.

## Further consequence — what computation can be replaced?

Given m distinct computed sources and the corresponding values for free, [PoUW.joint](Accounting/Compute/Replay.lean) and [Accounting.compute](Accounting/Compute/Block.lean) replace those gates and reconstruct the trace. If a match depends on the correctness of declared blocks, exclude the positions whose prerequisites intersect the excluded blocks. A sampling argument must bound the risk that an incorrect block in M escaped exclusion. Costs and savings use the same family X.

**Topology is a further claim.** Equal gate functions can have different predecessors. Inferring the physical inputs to an actual block requires a separate argument about its boundary. The replacement theorem makes no such assumption. It constructs an alternative computation.

Whitepaper §5.2 · Compute notes · [Proofs of exact trace cost](Accounting/Compute/Trace.lean) · [Input variation](Examples/WorkInputs.lean)

## What the production sources establish

| Source | Conclusion and limit |
|---|---|
| [Pearl+ verdict proofs](https://github.com/compute-verification/verity/blob/deb9699bba99c6c99dd9986227089e8e3c20f118/security/Proofs/Properties/Pouw/PearlPlus/Verdict.lean) | For ⟨P,V⟩ = 1 in this checker, the sampled A and B rows open at the specified positions against their roots. The verifier [recomputes the salted tile](https://github.com/compute-verification/verity/blob/deb9699bba99c6c99dd9986227089e8e3c20f118/security/Properties/Pouw/PearlPlus.lean) and checks its transcript leaf. If a y root is present, it checks the corresponding unscaled outputs. An over-bound tile can be uncredited under the configured rule. The [published number](https://github.com/compute-verification/verity/blob/deb9699bba99c6c99dd9986227089e8e3c20f118/security/Properties/Pouw/PearlPlus.lean) follows the credit formula. These are facts about the checker's inputs and verdict. |
| [Isolated node statement](https://github.com/compute-verification/verity/blob/deb9699bba99c6c99dd9986227089e8e3c20f118/security/Definitions/Pouw/Guarantees/PouwWork.lean) | Given detection, luck, a [conjectured work floor](https://github.com/compute-verification/verity/blob/deb9699bba99c6c99dd9986227089e8e3c20f118/security/Definitions/Pouw/Assumptions/PouwFloor.lean) and no incoming help, the probability of ⟨P,V⟩ = 1 together with less than the stated amount of work outside a marking is bounded by the sum of three errors. The statement concerns the total on the node. |
| [Pearl-C system statement](https://github.com/compute-verification/verity/blob/deb9699bba99c6c99dd9986227089e8e3c20f118/security/Definitions/System/Accounting/Compute/Pouw.lean) | Its separate machine game uses an explicit premise tying charged work to gates in the declared window. It provides no identification of their functions across data. |

These are source readings at the linked revision. The [served path](https://github.com/compute-verification/verity/blob/deb9699bba99c6c99dd9986227089e8e3c20f118/verity/protocols/accounting/compute/pouw/README.md#L3-L17) also needs independent assurance that the relevant commitment predates release of the salt. In particular, do not infer that all operands, later choices of Ĉ or all the prover's inputs are fixed by the commitment to B.

## What can be subtracted

Fix a family E of runs and one gate layout. Let τ be **all actual gate values**, R the named raw inputs and constants, and T the values from Ĉ given to a comparison circuit. A bit position is a Boolean function on E. A fixed wire can be copied for free. Each computed bit costs one gate. An inversion costs a gate in this model.

Write d(E,T) for the minimum gates needed by one circuit with fixed input and output wiring to recover τ from R and T on every run in E. [Lean proves](Accounting/Compute/Trace.lean) the following identities for evaluated Boolean circuits whose raw inputs are available.

    d(E,T) = number of distinct functions in τ missing from R and T
    d(E,∅) − d(E,T) = number of distinct functions in τ supplied by T but absent from R

Each missing function needs a separate gate. Conversely, keep its earliest producer in C and redirect uses of its copies. This argument prices the **entire trace**. Applying that count to selected output bits alone could overlook hidden intermediate gates. It has no automatic conversion into GPU time or multiply-adds.

The whitepaper fixes the data, initial state and wiring. It asks for a salt set X containing the observed salt, with μ(X) above a specified threshold, on which d(X,T) ≤ |C| − m. Establishing this for Pearl+ is open. Even if it holds, |C| − d(X,T) includes the effects of duplicate computations and of fixing the data. The second identity isolates the saving supplied by Ĉ.

## Two ways variation matters

The order of the quantifiers changes the question. Even giving each fixed input *all* salts leaves a gap.

    For every x there is a circuit Qₓ that works on every salt.
    There is one circuit Q that works on every x and every salt.

The first permits the wiring of Qₓ to encode information about x. The second can still read x, but must compute whatever selection depends on it. The second implies the first. The reverse implication fails even when the verifier receives the desired value every time.

**1. Some work was free because the data was fixed.** In [WorkInputs](Examples/WorkInputs.lean), the actual arithmetic fragment computes ¬s, x XOR y and (x XOR y) XOR s. Here s is one salt bit, y selects a matrix row and x is private. The same three gates run throughout. All four [byte tile equations](../../evidence/Examples/Matrix/Circuit.lean) hold in every case. The low bit of a formed product supplies ¬s. The decoder sees all 128 declared bits.

| What varies | Raw inputs only | Raw inputs and Ĉ | Saving from Ĉ |
|---|---:|---:|---:|
| s for any fixed x,y | 1 | 0 | 1 |
| y and s with x = 0 | 2 | 1 | 1 |
| x, y and s | 3 | 2 | 1 |

The first row can hardwire the parity of x,y and select either s or ¬s. That choice stops being free when the parity varies. The declaration still saves exactly one gate. The example prices an arithmetic fragment and excludes proof generation, messaging and commitments.

**2. A genuine saving can disappear.** In [Moving.sent](Examples/WorkInputs.lean), one program has private x before receiving two challenge bits s,t. It computes

    a = x XOR s
    b = a AND t
    c = b XOR t
    send b if x = 0, otherwise send c

The message is always s AND t. Giving the decoder that bit saves one gate at either fixed x. At x = 0 the cost falls from 2 to 1. At x = 1 it falls from 3 to 2. Across both inputs it stays at **3 with or without the bit**. The observed message is correct in all eight runs and its producer changes. The program model counts only executed Boolean operations. If a device realizes the send through a gate that explicitly computes the selected bit, include that gate in C and price the resulting circuit separately.

These examples check implications between mathematical claims. Neither simulates a production Pearl+ verdict.

## Applying the result to Training

**A useful sufficient condition.** [PoUW.across_inputs](Accounting/Compute/Trace.lean) separates two obligations. First show that fixed actual positions supply the selected declared bits *throughout* the compared family. Then show that those bits are distinct functions and cannot be copied from raw inputs or constants. The second step can use just one subset, such as all salts for one fixed input. Its witnesses remain valid on the larger family. The first step cannot use that shortcut. [WorkInputs.stable](Examples/WorkInputs.lean) proves the positive case.

**The weaker condition consumed downstream.** Any one comparison circuit that recovers τ on the learner's whole family within u gates suffices. [Learning.trade_gates_for_bits](Training/Recovery.lean) combines it with a decoder for T using g gates and k advice bits. Supply the u computed bits of the comparison circuit as extra advice. This yields one decoder for τ using g gates and k + u advice bits. Projecting its outputs recovers any fixed collection of [training operands](Training/Conjecture.md) within the same budget. The training hypothesis stays separate.

This step requires pricing exactly the T used by the comparison. If t correct policy blocks supply T with tc gates and tk bits, the resulting bound is $X\xrightarrow{tc,\,tk+u}\tau$, where $X$ supplies the free inputs and constants. Giving the comparison every declared bit and pricing only the sampled ones would invalidate the argument. A varying salt set, varying incorrect blocks M or an input-dependent unrolling also needs an explicit argument that one comparison still works on the required domain. A fresh choice of decoder per dataset does not suffice.

**Next proof obligation.** For a single salted product, specify the exact operand and result bits fixed by the checked messages, the history at each release and the set of choices still possible afterwards. Derive a common correspondence or charge the actual selection circuit. If that only covers fixed data, retain the fixed-data conclusion. A separate argument must justify any transfer to the learner's data family.
