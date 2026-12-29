# What can PoUW tell us about the actual circuit?

Fix a family $\Omega$ of inputs. In a salt experiment, hold the data, initial state and wiring fixed and vary the salt. For each run $w$, let $Z(w)$ be an ordered tuple of actual values and $\hat Z(w)$ the corresponding bits of the declared circuit $\hat C$. The [compute accounting theorem](../README.md#compute-accounting-with-spot) uses agreement on a subset of these positions and a separate bound on the cost of recovering the actual trace.

To bound how often the prover can also solve a private task, choose a [transfer argument](../README.md#transfer-to-a-private-task). For the fixed-circuit proof, the first two questions below concern correspondence. The third concerns a lower bound on the work. That proof also needs a low-communication way to generate the checked values and an argument for recovering the private answer.

## 1. Did the bits occur where required?

For each required position i, the actual source at that position must exist and carry $\hat Z_i(w)$. [Materialized](../Definitions/Correspondence.lean) expresses this for a single run. The construction must identify the positions independently of the bit values. Choosing between a constant zero and a constant one after seeing the answer would be vacuous.

For a commitment, [Produced](../Definitions/Protocols/Commitment.lean) names the actual block, its input sources and the gates carrying the observed receipt. This relation permits other inputs to the block. It gives no lower bound on the cost of the commitment function by itself. With the same sources across the family, [correspondence](Protocols/Commitment.lean) supplies both the input positions and the receipt bits for one joint calculation.

[`Produced.opening`](Protocols/Commitment.lean) identifies the selected inputs of that block with the value in a checked opening. This requires evidence of production, a valid opening for the actual inputs and binding for the same key. Binding fixes the value. It need not fix the blinding randomness or tell us which block produced the receipt.

For a hash, use the ordered data inputs of an actual query in $C$. [Pearl+](#from-the-run-commitment-to-actual-inputs) separates two questions. Did anyone hash these bytes by the deadline? Did the prover supply them on the devices in scope?

In the transparent reference, each of 16 frames contains eight value bits followed by eight blinding bits. [Requirements.materialized](../../evidence/Proofs/Accounting/Enforced.lean) takes positions 0–7 of the actual deliveries at ticks start + 2j. [Port.already_inputs](../../evidence/Proofs/Examples/Realized.lean) proves these 128 functions can all be primary inputs. This relation alone gives no positive lower bound on fresh work.

## 2. Do the same gates compute the required functions?

[Matches](../Definitions/Correspondence.lean) states the functional correspondence for selected positions J and eligible actual gates S.

    ∀ i ∈ J, ∃ g ∈ S, ∀ w ∈ Ω, τ_g(w) = Ẑᵢ(w).

The gate is chosen before varying w. Fixed source locations and materialization throughout a nonempty Ω suffice. The converse need not identify the gate that supplied a particular message. To credit a computed gate, locate one explicitly or show that every primary input differs somewhere. For each pair of positions, a run where the bits differ forces different sources. [Matches.assign](Correspondence.lean) makes this choice once, across all blocks and periods under consideration.

## 3. What did producing the whole tuple cost?

On one fixed circuit, select a block S containing the producers. Supply the values entering S from the stated inputs R by fixed wires. If its designated outputs supply Z throughout Ω, then

    R ⟶[eval, Ω, c, 0] Z   where c counts the computed gates in S.

[Accounting.producers](Accounting/Compute/Block.lean) constructs this circuit by keeping S and replacing incoming dependencies with inputs. [Accounting.work_lower_bound](Accounting/Compute/Block.lean) transfers an independently established lower bound on c to actual work in S. Changing the allowed inputs changes the claim. In particular, if R already supplies Z, a zero-cost projection suffices.

With a legal pebbling, [resources_of_materialization](Accounting/Tradeoff.lean) also allows incoming bits as a second resource. The same argument gives a work bound when imports are capped and a traffic bound when the deadline caps work.

The price is joint. [SharedWork.tuple_cost](Examples/SharedWork.lean) proves the minimum for eight nominated positions is exactly two Boolean gates. All four positions in each period share one XOR. Adding eight independent costs would overcount by a factor of four.

## What computation can be replaced?

The [SPOT composition](Accounting/Compute/Sampling.lean) has two proofs. Choose the one whose premises the construction can justify on $\Omega$.

* **Price all positions jointly.** If $(X,Z)\xrightarrow{c,0}\tau$ and a fixed set of $m$ positions agrees with $\hat Z$ throughout $\Omega$, supplying those positions leaves at most $c+n-m$ gates for reconstructing the full trace. The cost $c$ must account for duplicates, imports and any input-dependent selection. It must hold even on runs with incorrect blocks, outside the stated error events.
* **Locate only the survivors.** If the actual circuit has at most $G_{\max}$ computed gates and the $m$ surviving bits occur at distinct fixed computed gates, [rewire those gates](Accounting/Compute/Replay.lean) to obtain a bound of $G_{\max}-m$. This route makes no claim about the other positions. Pairwise differences on $\Omega$ suffice to separate the sources.

**Topology is a further claim.** Equal gate functions can have different predecessors. Inferring the physical inputs to an actual block requires a separate argument about its boundary. The replacement theorem makes no such assumption. It constructs an alternative computation.

Whitepaper §5.2 · Compute notes · [Proofs of exact trace cost](Complexity/Trace.lean) · [Input variation](../../evidence/Proofs/Examples/WorkInputs.lean)

## What the Pearl+ checker establishes

On acceptance in the reference run, [requested_tile](../../evidence/Constructions/Accounting/PearlPlus.lean) follows each tile on the verifier's list through three checks.

1. **Operands.** The selected A rows and B columns open at the prescribed positions against the pass's roots. The verifier recomputes the formed products $\tilde C$ and the peeled words $U$ from the opened data and the pass's salt.
2. **Transcript.** The tile opens against the transcript root. Its digest covers both arrays. Within each row, each chunk of up to 32 columns contains the $\tilde C$ words followed by the $U$ words. Each word occupies four little-endian bytes. For payload byte $i$ starting at zero, [byte_in_segment](../../evidence/Constructions/Accounting/PearlPlus.lean) gives segment $\lfloor i/1024\rfloor$ and byte $128 + (i \bmod 1024)$ in that hash input. The first 128 bytes encode the segment header.
3. **Served output.** [loaded_output](../../evidence/Constructions/Accounting/PearlPlusOutput.lean) requires a separate Y root for every call with at least one eligible cell. On each requested tile of such a call, the real rows open against that root. For every selected column the opened word exists and equals the unscaled $U$ value in the checker's BF16 encoding. The standalone tile checker alone allows an absent Y root.

The uncredited rule can retain an over-bound tile with zero credit. The checks above still apply. A tile outside the verifier's list needs a separate sampling argument.

**What SPOT must share.** For a nominated bit of $\tilde C$ or $U$, the parent must identify the same operands, salt, arithmetic and position in $\hat C$. An output check on Y alone leaves the internal words unspecified. The parent must justify which locally correct blocks imply agreement at that position. SPOT bounds how many positions survive.

### From the run commitment to actual inputs

Let $r$ be the run commitment. Take a snapshot $Q$ of the hash inputs seen by the time $r$ is fixed, before the sampling challenge. Include preprocessing, prior periods and helpers. This is a mathematical history. The protocol need not transmit it.

**What Lean proves.** On acceptance, [requested_segments](../../evidence/Constructions/Accounting/PearlPlusMaterialization.lean) gives the following alternative for each requested tile, for any $Q$.

* Every segment of the checked payload, with its header, occurs in $Q$.
* A message checked along this path is absent from $Q$, yet its hash matches a target fixed by $r$ and $Q$.

To see why, start with $r$. Unless the second case occurs, the input that hashes to $r$ is in $Q$. That input contains the pass's transcript root. Repeat down the Merkle path. The HM96 leaf contains a masked digest and the hash of its blinding salt. The two earlier hash inputs together fix the unmasked digest. Its input lists the segment hashes, so the same argument locates each segment separately. The prover can stream the tile.

**What a deployment must justify.**

1. **Timing.** Establish that $r$ was fixed by the deadline and before the sample was known. With a coin record, Lean proves agreement on its commitment and source. The [checker](../../../verity/protocols/accounting/compute/pouw/verifier/lean/pearlplus/PouwPearlPlus/Check.lean) also permits a bare source. Neither equality nor a bare source proves chronology.
2. **Hash model.** Bound the probability of the second case over the run. Count every fresh query after the cutoff, including the verifier's. Ordinary binding only compares two openings. Here even the first opening needs an earlier computation.
3. **Attribution.** For each query in scope, identify an actual call by the cutoff and its ordered input wires in $C$. [materialized_or_external](../../evidence/Constructions/Accounting/PearlPlus.lean) gives materialization of the nominated bits or identifies a required segment with no in-scope query. A helper could send only a digest. [The node accounting statement](../../../security/Definitions/Pouw/Guarantees/Headline.lean#L50-L56) flags precisely this distinction. An earlier call also need not lie after the work salt.

**How small could the hash error be?** In an ideal model, suppose each fresh reply is conditionally uniform on 512 bits given the history, including $r$. Let $u$ count 64-byte windows in earlier inputs, $t$ bound the number of earlier queries and $q$ bound the number of later ones. There are at most $1+u+t^2$ targets. Count the root, every literal window and one possible unmasked digest per ordered pair of earlier HM96 inputs. A union bound gives $q(1+u+t^2)/2^{512}$ with fixed upper bounds. This estimate assumes all prior information about the oracle is accounted for. The Lean result uses the reference SHA-512 code and leaves the probability open.

The earlier [Merkle extraction proof](../../../security/Proofs/Pouw/MerkleExtract.lean#L346-L368) treats an ideal oracle with a direct leaf and binary nodes. The [machine assumption](../../../security/Definitions/Pouw/Assumptions/ShaRealize.lean#L213-L257) concerns a different protocol. Neither supplies Pearl+ with a history of actual calls. Even with that history, fixed sources across $\Omega$ are a further premise of [match_inputs](Correspondence.lean). Joint cost is separate.

## Other production results

| Source | Conclusion and limit |
|---|---|
| [Isolated node statement](https://github.com/compute-verification/verity/blob/deb9699bba99c6c99dd9986227089e8e3c20f118/security/Definitions/Pouw/Guarantees/PouwWork.lean) | Given detection, luck, a [conjectured work floor](https://github.com/compute-verification/verity/blob/deb9699bba99c6c99dd9986227089e8e3c20f118/security/Definitions/Pouw/Assumptions/PouwFloor.lean) and no incoming help, the probability of acceptance together with less than the stated amount of work outside a marking is bounded by the sum of three errors. The statement concerns the total on the node. |
| [Pearl-C system statement](https://github.com/compute-verification/verity/blob/deb9699bba99c6c99dd9986227089e8e3c20f118/security/Definitions/System/Accounting/Compute/Pouw.lean) | Its separate machine game uses an explicit premise tying charged work to gates in the declared window. It provides no identification of their functions across data. |

These are source readings at the linked revision. The [served path](https://github.com/compute-verification/verity/blob/deb9699bba99c6c99dd9986227089e8e3c20f118/verity/protocols/accounting/compute/pouw/README.md#L3-L17) also needs independent assurance that the relevant commitment predates release of the salt. In particular, do not infer that all operands, later choices of Ĉ or all the prover's inputs are fixed by the commitment to B.

## What can be subtracted

Fix a family Ω of runs and one gate layout. Let τ be **all actual gate values**, X the raw inputs and any free constants, and T the additional tuple supplied to a comparison circuit. A bit position is a Boolean function on Ω. A fixed wire can be copied for free. Each computed bit costs one gate. An inversion costs a gate in this model.

Write d(Ω,T) for the minimum gates needed by one circuit with fixed input and output wiring to recover τ from X and T on every run in Ω. [Lean proves](Complexity/Trace.lean) the following identities for evaluated Boolean circuits whose raw inputs are available.

    d(Ω,T) = number of distinct functions in τ missing from X and T
    d(Ω,∅) − d(Ω,T) = number of distinct functions in τ supplied by T but absent from X

Each missing function needs a separate gate. Conversely, keep its earliest producer in C and redirect uses of its copies. This argument prices the **entire trace**. Applying that count to selected output bits alone could overlook hidden intermediate gates. It has no automatic conversion into GPU time or multiply-adds.

The same proof gives an exact trade between arbitrary advice and gates in this model. [Complexity.trace_advice_iff](Complexity/Trace.lean) proves

$$
X\xrightarrow{c,k}\tau \quad\Longleftrightarrow\quad X\xrightarrow{c+k,0}\tau.
$$

Each extra input wire can supply at most one missing function. Conversely one can send up to $k$ missing functions as advice and compute the rest. The equivalence requires the **whole trace**, a single gate layout and all raw inputs. For a single output the rule already fails. Parity of three independent input bits takes two binary XORs, or zero gates if one advice bit supplies the answer. Timing and bandwidth also constrain which advice can arrive.

The whitepaper fixes the data, initial state and wiring. It asks for a salt set Ω containing the observed salt, with μ(Ω) above a specified threshold, on which d(Ω,T) ≤ |C| − m. Establishing this for Pearl+ is open. Even if it holds, |C| − d(Ω,T) includes the effects of duplicate computations and of fixing the data. The second identity isolates the saving supplied by Ĉ.

## What changes when the inputs vary

The order of the quantifiers changes the question. Even giving each fixed input *all* salts leaves a gap.

    For every x there is a circuit Qₓ that works on every salt.
    There is one circuit Q that works on every x and every salt.

The first permits the wiring of Qₓ to encode information about x. The second can still read x, but must compute whatever selection depends on it. The second implies the first. The reverse implication fails even when the verifier receives the desired value every time.

**1. Some work was free because the data was fixed.** In [WorkInputs](../../evidence/Proofs/Examples/WorkInputs.lean), the actual arithmetic fragment computes ¬s, x XOR y and (x XOR y) XOR s. Here s is one salt bit, y selects a matrix row and x is private. The same three gates run throughout. All four [byte tile equations](../../evidence/Examples/Matrix/Circuit.lean) hold in every case. The low bit of a formed product supplies ¬s. The decoder sees all 128 declared bits.

| What varies | Raw inputs only | Raw inputs and Ĉ | Saving from Ĉ |
|---|---:|---:|---:|
| s for any fixed x,y | 1 | 0 | 1 |
| y and s with x = 0 | 2 | 1 | 1 |
| x, y and s | 3 | 2 | 1 |

The first row can hardwire the parity of x,y and select either s or ¬s. That choice stops being free when the parity varies. The declaration still saves exactly one gate. The example prices an arithmetic fragment and excludes proof generation, messaging and commitments.

**2. A genuine saving can disappear.** In [Moving.sent](Examples/Moving.lean), one program has private x before receiving two challenge bits s,t. It computes

    a = x XOR s
    b = a AND t
    c = b XOR t
    send b if x = 0, otherwise send c

The message is always s AND t. Giving the decoder that bit saves one gate at either fixed x. At x = 0 the cost falls from 2 to 1. At x = 1 it falls from 3 to 2. Across both inputs it stays at **3 with or without the bit**. The observed message is correct in all eight runs and its producer changes. The program model counts only executed Boolean operations. If a device realizes the send through a gate that explicitly computes the selected bit, include that gate in C and price the resulting circuit separately.

**3. The surviving positions can change.** [Moving.changing_positions](Examples/Moving.lean) uses the same three gates. Let $r=s\land t$. Take $Z=(b,c)$ and $\hat Z=(r,x\land r)$. With $x=0$ the first position agrees for every challenge. With $x=1$ the second does. Supplying $Z$ leaves one gate to compute. If one position agreed across the whole family, the two-gate bound would follow. Even supplying **both** declared bits still requires three gates. A count of survivors on each input cannot replace agreement at the same positions across inputs.

When the incorrect blocks vary by input, one conservative choice is to exclude every position lost anywhere on $\Omega$. With $M_x$ the incorrect stage-one blocks on input $x$, the common positions are

$$
\bigcap_{x\in Ω}J(M_x) = J\left(\bigcup_{x\in Ω} M_x\right).
$$

The deterministic [reconstruction bound](Accounting/Compute/Sampling.lean) applies to these positions once agreement holds. Sampling one run gives no bound on the size of this intersection without another argument. The examples above make no claim about production Pearl+.

## One tile across four salts

In the [direct matrix example](../../evidence/Examples/Accounting.lean), keep the eight operand bytes fixed at 1 through 8. Vary bits 0 and 2 of the salt independently. The four salted products for tile 0 are 33, 46, 38 and 53. Suppose the verifier selects tile 0 and returns 1 in each run, and the same program reproduces the replies with the same unrolled circuit in all four runs.

1. **Materialization.** The transparent commitment contains the product byte. `Checks.formed` locates each of its bits at the actual output for that reply. An opaque commitment would require a separate argument about its inputs.
2. **Causality.** The prover sends the table after the salt and before tile selection. Its location in the replay is fixed. `acrossInputs` identifies one source gate per bit across the four runs because the unrolled circuit, including its output map, stays fixed.
3. **Complexity.** The low five bits have distinct truth tables across the four salts. None is constant or a copy of a salt bit. If every primary input is constant across the runs or a copy of a salt bit, `fiveGates` gives at least five distinct computed Boolean gates in this circuit.

This counts gates once, even if other parts of the protocol reuse them. It gives no placement, no cost per multiplication and no conclusion about an unchecked tile. A proof for varying unrollings would have to account for how the program selects its outputs.

## Applying the result to Training

**A useful sufficient condition.** [Complexity.across_inputs](Complexity/Trace.lean) separates two obligations. First show that fixed actual positions supply the selected declared bits *throughout* the compared family. Then show that those bits are distinct functions and cannot be copied from raw inputs or constants. The second step can use just one subset, such as all salts for one fixed input. Its witnesses remain valid on the larger family. The first step cannot use that shortcut. [WorkInputs.stable](../../evidence/Proofs/Examples/WorkInputs.lean) proves the positive case.

**The weaker condition consumed downstream.** Any one comparison circuit that recovers τ on the learner's whole family within u gates suffices. [Learning.trade_gates_for_bits](Training/Recovery.lean) combines it with a decoder for T using g gates and k advice bits. Supply the u computed bits of the comparison circuit as extra advice. This yields one decoder for τ using g gates and k + u advice bits. Projecting its outputs recovers any fixed collection of [training operands](Training/Conjecture.md) within the same budget. The training hypothesis stays separate.

This step requires pricing exactly the T used by the comparison. If t correct policy blocks supply T with tc gates and tk bits, the resulting bound is $X\xrightarrow{tc,\,tk+u}\tau$, where $X$ supplies the free inputs and constants. Giving the comparison every declared bit and pricing only the sampled ones would invalidate the argument. A varying salt set, varying incorrect blocks M or an input-dependent unrolling also needs an explicit argument that one comparison still works on the required domain. A fresh choice of decoder per dataset does not suffice.

The four-salt example holds the data fixed. Applying it to a family of datasets still requires common sources or a bound that includes the cost of selection across that family.
