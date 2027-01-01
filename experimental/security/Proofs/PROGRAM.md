# From one program to many circuits

Fix $P$ and $z$ before the random draws. Write $\langle P(z),V(r)\rangle=1$ for acceptance. Let $C$ be the actual circuit through that decision. The verifier sees the declaration message $d$, which may hide $\hat C$.

The accounting model specializes [Program](../../verity/circuits/Program.lean) to Boolean wires and a supplied gate basis. A prover can read and emit bits during a scan. A conditional chooses one arm using a bit already available. The [closed reference program](../../verity/circuits/ProgramCode.lean) uses the same executor with NAND as its only gate. The price of interpreting code on hardware remains a separate question. No reference prover function is imposed on P.

## What P gets and when

| When | Bits available to P |
|---|---|
| Before the first round | Constants, registered values, prior state and private inputs from $z$, then the first batch of private coins. |
| When the reference execution records a delivery to P | A choice if P participates in either arm, or a signal that its action ran or was skipped. A reached action receives the routed arguments in order. |
| At reached prover turn $i$, starting at zero | External batch $i$ from $z$ and private coin batch $i+1$. |
| During a send | P selects every outgoing bit from the gates already available. |

Fix the entire external sequence in advance. The prover can adapt to messages it receives. [Replay](../Properties/Computation.lean) projects [one execution](../Properties/Execution.lean) onto $P$. The graph runs the other parties and uses candidate replies for $P$. A single program must reproduce every reached reply, in order, and may remember earlier turns across checks. A reached action consumes one batch even if it aborts. A skip delivers a control bit. Skips, choices and other parties’ actions consume no prover batch.

For the bit program, an abort is `0`. A message begins with `1`, carries each bit $b$ as `1b`, and ends with `0`. A skipped round emits nothing. The [uniqueness proof](Computation.lean) prevents reassigning bits between adjacent replies. This convention governs replay only. Physical traffic requires separate evidence.

[Realizes](../Properties/Computation.lean) checks a prefix through a decision. Full replay also requires the program to halt. [Lean proves](Computation.lean) that later messages and aborts leave an earlier replay unchanged. Two realized prefixes of the same run give growing circuits. The [period theorem](Period.lean) charges a positive verdict without a matching replay separately. All runs stay in the denominator. In the full [period experiment](../Properties/Period.lean), `Experiment.Faithful` requires that every candidate table that replays for the same program, inputs and draw give the chosen verdict and assigned circuit. This prevents a table of aborts from suppressing a realizable acceptance.

Two facts connect those messages to accounting. [`published`](Period.lean) locates each bit of a reached prover reply at an output of the actual circuit for that same history. [`Realizes.fixed`](Computation.lean) compares two runs of one program. If the initial inputs, incoming events and send schedule agree through a fixed-width reply at the same offset, the reply agrees too. The later challenges and the rest of the two circuits can differ.

[Execution](Program.lean) adds one gate per initial or delivered bit and one per executed primitive. Even unused computations remain. Sending records a gate as an output, including repeated uses. A conditional records its controlling wire. Each reached conditional contributes one unit of work in addition to the computation gate count. The input-complexity machine prices emission separately. Lean proves that evaluating $C$ gives every recorded gate value and reproduces the sends. A shared prefix fixes the earlier gates, their values, the tested wires and the sends up to that cut, even when later paths have different lengths. Continue from the earlier state to model another period.

For any single-output gate basis with Boolean branch conditions, [unrolling](Unroll.lean) reconstructs the circuit and the reached annotations from a complete sequence of decisions. `Program.execute_of_unroll` recovers the execution from the input values, the gate equations and agreement with the decisions. For consistent decisions, `Unroll.assign` gives the partial trace on the distinct tested gates. `Program.agrees_iff` proves that agreement with this partial trace checks every decision.

**Randomness.** The experiment pairs every prover tape with every joint verifier and attester tape. Repeated entries count with multiplicity. A fresh challenge must also have its claimed distribution conditional on the information already available to $P$. The [examples](Examples/Program.lean) compare guessing with echoing a delivered challenge. Inserting a private attester action leaves the fixed guess experiment unchanged. Timing in physical clock ticks requires a separate argument.

## Where accounting changes

In the example’s AND/XOR basis, take a private selector b. If b is zero, P computes XOR(1,1). If b is one, P computes AND(1,1). Each run has one primitive, the same operand wires and values, and one output. The output is b. The selected operation carries information absent from the operand wires of either realized path. [control_matters](Examples/Program.lean) disproves determination by those operands. If the selector arrived on an already recorded link, that record can suffice. Charging again for the branch would overstate the information.

| Claim | What survives variation of $C$ | What needs an additional argument |
|---|---|---|
| Timing and SPOT | Earlier transmissions are fixed for one P and a common input prefix. | Bind the candidate declaration before sampling. Sample with the required freshness. A later choice of circuit cannot retroactively fix a candidate. |
| Compute accounting | Count the executed primitives in each realized path. Check the sampled equations in $\hat C$. | Bound the cost of a single reconstruction across inputs. Fixed sources for the credited values suffice. A [correct send whose source changes](WORK.md) can lose the whole saving. |
| Storage and bandwidth | A legal pebbling bounds retained copies and actual moves in a run. | Compare alternative probes from the same earlier state. Reusing one list of gate addresses across probes requires fixed wiring. Bound later addressing, routing and control through what the receiver can observe. |
| Network | The named, fully mediated port still constrains the actual frame stream under the attester and placement hypotheses. | Bound what the receiver can infer beyond that stream, including retained state, local inputs, control and other channels. |
| Joint learning | Count possible observations jointly over the whole family of runs. | A common rule must recover the replies, and given the store, the predictor. A successful predictor chosen independently on each run could already contain the answer. |

Keep a single placement and copy schedule for all claims about a given run. The physical model still has to justify tick assignments against release times and count the cost of control or include it in hardware feasibility. A fixed unrolling with explicit selectors is also valid when that is the appropriate implementation.

## The adaptive matrix result

[Learning.adaptive](../../evidence/Proofs/Training/Adaptive.lean) allows a different circuit, placement and copy schedule per run. It assumes that every counted trial meets [the joint requirements](../../evidence/Proofs/Accounting/Enforced.lean). The [channel bound](../../evidence/Proofs/Accounting/Receiver.lean) gives at most 2²⁰² distinct delivery histories of 256 bits each. Applying this to one prover requires both a realization of the exchange and justification of those requirements.

Let Z be additional information with at most q possibilities. Require that equal frames and Z imply equal five-byte replies, and, for the same store, equal predictors. These two implications specify what the hardware model must justify. They allow arbitrary internal variation that has no additional observable effect.

The record has at most 2²⁰² q possibilities. The five independent store bytes occupy 40 bits of that capacity. Beating 75% on the specified task identifies its 184-bit answer. The resulting joint fraction of all runs is at most

    min(1, q · 2^(202 − 40 − 184)) = min(1, q · 2⁻²²).

q = 1 preserves the fixed receiver result. [A separate Lean check](../../evidence/adaptive.lean) derives this case for the existing 512-gate receiver from its legal transfers, empty starting memory and absence of fresh local inputs. One additional independent bit can double the bound. With 22 extra bits this argument alone gives no exclusion. This is an upper bound, with no claim that an implementation can attain it. The theorem counts any event E satisfying its premises. To cover all positive verdicts, establish the premises for every such run or account for exceptions separately. An unconditional training exclusion also needs a bound on refusals.

## When the circuit depends on the inputs

For each run w, select the computed gates on the same devices X during the same ticks. The resulting blocks may have different gates, different wiring and different sizes. Compare the bits the devices can observe. Gate numbers have meaning only in their own circuit.

[The two-tick example](Examples/Local.lean) isolates the problem. The same program P chooses between AND and XOR using a private selector. Both operations read two copies of the constant true. A proposed placement leaves the selector off the chip. The wiring admits an empty store and no transfers, yet the result changes. The reason is that the selector picked the instruction. A record of just the operands misses that choice.

Now send the selector at tick zero and retain it for tick one. [The proof](Examples/Local.lean) checks that both runs obey the same rule. The chip stores the incoming bit and then emits the stored bit. This accounts for the observed result in this example. It establishes no general equivalence of programs or hardware costs.

For any number of ticks, one sufficient condition is a single function shared across the compared runs.

```text
(stored[t+1], output[t]) = step(t, stored[t], arrivals[t], otherInputs[t])
```

* Use the actual ordered contents and incoming bits from the same pebbling as the resource claims. Include lengths. If the addresses, local inputs, timing or control supply additional information, make that information explicit in otherInputs.
* [Accounting.by_tick](Accounting/Local.lean) proves that matching starting contents and matching inputs through the first k ticks imply the same outputs during those ticks and the same contents at the next cut. Later inputs may differ. The proof also covers k = 0.
* [Learning.local_observations](../../evidence/Proofs/Training/Adaptive.lean) applies this to 32 ticks. Fixed functions recover the replies from the outputs and the predictor from those outputs and the store. Take Z to be the starting contents together with the other inputs. Count their joint possibilities once. The [512-gate example](../../evidence/adaptive.lean) checks the case q = 1.

On real hardware the remaining obligation is to justify the step equation and the size of Z. A legal pebbling checks the data dependencies for each realized circuit. By itself it places no limit on the information carried by the choice of instructions across runs.

## Using one observation across the resource claims

Use the [same counting rules](Accounting/Capacity.lean) in each of these cases.

* **One program.** If the receiving device holds up to s bits and the other inputs have H possibilities, the 184-bit example above permits q = (2^(s+1) − 1) H. Use a smaller joint q if available. Indexed addresses and instructions must be determined by the record or included in H.
* **Consecutive periods.** With registration drawn from at most 2^r choices, the matrix link over m periods permits at most 2^(r+192m) delivery histories. Multiply by the starting-state and other-input bound once for the whole window to bound all outputs together with final storage. There is one uninterrupted run with the same registration. An intervening reset or a newly supplied value must be included. This statement concerns network information and carries no repeated sampling guarantee.
* **Compute.** Group runs by a choice that fixes the unrolling, placement, declaration, readout and assignment of credits. If there are at most a choices and each accounts for at most b bits of output, the record has at most a × 2^b possibilities. Establish the credit hypotheses separately within each group. The [branch example](Examples/Local.lean) has two constant outputs, one per choice. Dropping N would falsely predict a single output.

If the receiver bound on that same record is r, use min(r, a × 2^b). A selector revealed by a network frame has already been counted on the receiver side. The work argument need not give any improvement if the number of choices is large. The Lean proof bounds information. It supplies neither an efficient common simulation nor evidence that the physical device actually performed each credited operation.
