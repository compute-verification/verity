# Verity Core

A protocol is a pure function that builds a [dataflow graph](Dataflow.lean). Start with [one period](protocols/Verity.lean). The prover supplies one declaration. The verifier checks a policy, a proof and a list of resource claims against that same message. It returns one bit.

```python
def period(declaration, policy, proof, accounting):
    checks = all_checks(verifier, [test(policy), proof, *accounting])
    return plug(declaration, checks)
```

Each check takes one message and returns one result. It can contain many parties, challenges or smaller checks. A result is a reference to an existing message, so connecting a declaration to six checks still asks the prover for it once. The [security argument](../security/README.md#composition) explains what else must hold when the declaration hides several private values.

## What circuits and protocols share

[Dataflow](Dataflow.lean) describes how a finite computation uses earlier results. A reference names an input or a result already in scope. A node can supply several consumers. The graph has five forms.

| Form | Meaning |
| --- | --- |
| `apply(op, args)` | Run one operation and bind its result. |
| `letMany(f, args)` | Bind several outputs of one pure function of earlier inputs. |
| `cond(bit, yes, no)` | Select between two fragments with the same number of outputs. Continue with the selected outputs. |
| `loop(body, args)` | Run one indexed body per item. Each body receives its own item and the previous carry. |
| `ret(refs)` | Return references in order. A repeated reference shares a result. |

`rewire` changes which inputs a graph reads. `plug` passes results to another graph. A `scan` returns the last carry and the outputs in item order. A `map` is a scan with zero carry wires. Each item is independent, even when the interpreter visits them in order. Two copies of a request can draw fresh bits independently. Returning one request's result twice makes only one request.

A protocol can use `letMany` when several consumers need different parts of one result. For example, SPOT prepares a list once. The capacity check reads its length and each proof reads its own statement. Putting the same function inside several callbacks would run it separately in each callback. A [wire function](protocols/Dataflow.lean) can read only the supplied inputs. It cannot request randomness, obtain private input or send a message. Circuit graphs use `GatesOnly` so every computation has to be expressed as gates.

Consider [choosing between two computations](../evidence/Examples/Rounds/Dataflow.lean) when one private input is unavailable. The interpretation of `cond` matters.

* [Fixed circuit](circuits/Dataflow.lean). Emit both arms and a selector gate for each output. Charge for both arms. For total Boolean operations, selecting after evaluation yields the same bits as evaluating the chosen arm.
* [Protocol](runtime/Dataflow.lean). Deliver the one-bit decision to the parties in either arm. Only the chosen arm makes requests. A missing or malformed selector disables both arms. Independent work continues. The caller supplies the delivery callback. It sees the decision and must respect its recipient list.

For a loop of at most $n$ iterations, `repeatWhen` takes one enable bit per position. If the intended count is $k$, the caller checks $k \le n$ and derives each bit as $i < k$. The [composition laws](../security/Proofs/Dataflow.lean) prove the resulting Boolean state equals $k$ iterations. If the prover supplies the bits, the verifier still needs to check their relationship to the claimed count. In a protocol, observing these decisions can reveal $k$.

The [scheduling theorems](../security/Proofs/Protocols/Dataflow.lean) cover every fragment that [`schedule`](protocols/Dataflow.lean) lowers to a list of rounds. All references are in scope, and the ordinary loop reproduces the source outputs and effects for any prefix and provider. An unresolved `cond` needs dynamic execution or an explicit transformation such as the [fixed schedule for recursion](#recursion).

The security model quantifies over [arbitrary prover programs](../security/Definitions/Computation.lean). A developer may implement the prover independently of these constructors.

## How parties compose

An [action](protocols/Dataflow.lean) is a round before wiring. It specifies a party, a private input request and a function with a fixed number of message arguments. Wiring it supplies the addresses. The parent chooses which results to expose. A scheduled round has five fields.

| Field | Meaning |
| --- | --- |
| `party` | Who computes the message |
| `dependencies` | Which earlier messages the party receives here, in argument order |
| `privateInput` | A fixed request, a request enabled by earlier messages, or none |
| `function` | A pure function of the private answer and those messages |
| `output` | Whether the parent can take this message as a result |

A dependency releases a message even when the function ignores its contents. In [two-stage SPOT](protocols/proof/SPOT.lean) the verifier receives the commitment before issuing the challenge. The challenge function forwards the supplied bits if their length matches the public width. A missing or malformed answer aborts the dependent rounds.

[Composition](protocols/Composition.lean) gives each child access to the parent inputs and its own earlier messages. `parallelChecks` takes one turn per unfinished child in order. A loop contributes its individual steps. A conditional takes one turn including the selected arm, so siblings stay outside its decision. Results arrive in completion order. `allChecks` requires each result to come from the verifier and combines them with AND. If a child ends on a branch result with no single known owner, give it an explicit verifier decision.

There are two ways to run a [period graph](protocols/Verity.lean).

* [Run it directly](runtime/Dataflow.lean) with `runFlow`. Earlier messages can select the work. For a two-party argument, `proof.mapOps Move.action` keeps those choices when the parent embeds it.
* [Lower it](protocols/Composition.lean) to [rounds](protocols/Round.lean) for party projection and replay. `lower` rejects unresolved choices and local bindings. For a fixed two-party child, [normalize](#recursion) it and compose its graph directly. `Graph.ofRounds` imports a child that already comes as a list of rounds. The memory and network attesters keep their own inputs.

[Lowering](../security/Proofs/Protocols/Dataflow.lean) preserves the result and provider effects of a closed graph whenever it succeeds. For a period, [Lean also proves](../security/Proofs/Protocols/Composition.lean) that the interleaving preserves each child's rounds in order, with its own private requests and dependencies. The final AND reads each designated result once. A child can designate an early answer and keep working, so the order of those answers can differ from the order in which the children finish.

The [private example](../evidence/README.md#private-declarations) uses two fresh two-bit challenges. The first selects a chain and the second selects a group of copies within it. [Batch.grouped](protocols/accounting/compute/Compute.lean) assigns each child to one group. An ideal checker stores the private layout and intermediate values, then checks every selected child. The verifier sees two receipts, the challenges and the decision. Implementing that check privately with a proof remains open.

A function sees only its arguments. A party can remember every message it has received in every child. When reasoning about a prover, check [what it already knows](runtime/Runtime.lean) across the entire composition.

## Which values does a check use?

The parent supplies the message that fixes the statement. [`onStatement`](protocols/Round.lean) applies a pure selector to the first dependency and passes the result and remaining messages to the check. A malformed statement gives zero. An absent message aborts the dependent round. Two checks using the same selector on the same message get the same result even when their samples differ.

For example, the [matrix period](../evidence/Examples/Rounds/Period.lean) supplies the memory attester's table once, before either memory challenge. PoUS and PoUB read that table at input zero. The verifier compares its commitments with the operand commitments in the declaration. The attester never needs the full declaration. This example exposes the table contents.

## What the runtime supplies

The [runtime](runtime/Runtime.lean) walks a lowered schedule once. Each reached round receives exactly its dependencies in order. A party's projection keeps the original indices. Reference execution and [prover replay](../security/Properties/Computation.lean) use the same loop.

```python
messages = receive(round.dependencies)
x = provide(round.private_input) if round.private_input else ()
return round.function(x, messages)
```

The request fixes **what** the party needs. The provider supplies the answer **when** the round runs. Lean checks that the request belongs to the party and that the answer has the type the function expects. The provider receives the request alone. It can sample fresh bits, return retained data or report a measurement.

For a timed memory read, the prover requests its store. Its function uses the address message to select the word. Once the reply arrives, the attester requests the elapsed time for that read. The address changes with the challenge. The requests stay fixed.

An absent dependency skips the round, including its private request. A missing answer or an aborted computation leaves that message absent. Independent rounds continue. A one-bit verdict of zero is a completed message. An empty message is also present, but cannot be a verdict.

`Message` is a list of bits. The [encoding helpers](protocols/Encoding.lean) pack fixed-width words for concrete examples. A verifier [combines the labelled results](protocols/Composition.lean) only if each belongs to it. [Lean proves](../security/Proofs/Conjunction.lean) that every selected result must be exactly `[true]` for the conjunction to return one.

## What each component supplies

| Component | Responsibility |
| --- | --- |
| [Circuit description](circuits/README.md) | Name subcircuits and their inputs and outputs in a growing declaration |
| [Commitment functions](protocols/proof/SPOT.lean) | A construction supplies the function. A parent can pass one result to several checks. |
| [Policy](protocols/policy/Inference.lean) | Check the proposed inference blocks against the policy parameters |
| [SPOT](protocols/proof/SPOT.lean) | Select parents, obtain the stage-two commitments, then select children and prove one statement per child |
| [Recursion](protocols/proof/Recursion.lean) | Commit to prover replies visible to the verifier and check openings against the issued challenges |
| [Compute accounting](protocols/accounting/compute/Compute.lean) | Check the sampling bound, verify the nominated bits and their prerequisites, and combine that check with the PoUW verdict |
| [PoUW](protocols/accounting/compute/PoUW.lean) | Issue a salt, receive the commitment, sample and check an opening |
| [Memory accounting](protocols/accounting/Attestation.lean) | Supply the same store to both probes and compare it with the declaration at the verifier |
| [PoUS](protocols/accounting/memory/PoUS.lean) | Check timed reads at the memory attester and report one bit |
| [PoUB](protocols/accounting/memory/PoUB.lean) | Obtain a pass receipt before challenging a position, then check the opening and timing |
| [Network accounting](protocols/accounting/Attestation.lean) | Compare the attester's traffic report with the declaration |

## Two-stage SPOT

1. The [partition](circuits/Partition.lean) assigns each gate in scope to a parent and one of its children. The declared circuit supplies the wiring. The protocol needs only the block indices and the number of children per parent.
2. The [sampling design](protocols/proof/Sampling.lean) selects parents, then selects one list of children across those parents. It can use a table or compute the list directly from the challenges.
3. [SPOT](protocols/proof/SPOT.lean) orders the commitments and challenges. It encodes each selected child as one statement and passes the statements to the supplied argument.
4. [Coverage](../security/Definitions/Protocols/SPOT.lean) bounds the probability that selection succeeds and checks no incorrect child when the set of incorrect parents is harmful. The application defines harm. The proof specifies the distribution of the challenges.

The caller commits to the stage-one inputs and outputs before entering `spot`. For a successful sample the order is

```python
s = design(declaration)
a = read_first(first_challenge())
parents = s.stageOne(a)
reply = commit_stage_two(witness, a, parents)
r = read_second(second_challenge())
selected = s.stageTwo(a, r)
statements = [encode(declaration, reply, a, b, k) for b, k in selected]
```

Each selected parent gets commitments to **all** its children's inputs and outputs before the second challenge. Shared values must agree with the earlier commitments. Every selected child must belong to a selected parent. A refused selection, failed decoding, missing statement or insufficient capacity prevents acceptance. A successful empty sample checks nothing and counts at full probability in coverage.

[`spotRequests`](protocols/proof/SPOT.lean) maps these four messages to the ordered list of calls. By default the protocol runs the argument once per statement. For one batched argument, give `batchWidth` in bits. SPOT checks each width and concatenates the entire list in order. The batched argument must establish the conjunction of all the statements. [Lean traces the verifier](../security/Proofs/Protocols/SPOTExecution.lean) through this same function in either mode.

For a new base argument, show that its decoder identifies the [selected child and the commitments to its inputs and outputs](../security/Properties/SPOT.lean). Show that any fixed false request passes with probability at most $\beta$ in its actual position. [The SPOT theorem](../security/README.md#what-follows-from-acceptance) charges that error once for the entire sample.

## Recursion

### What can vary?

An [`Interaction`](protocols/Dataflow.lean) is the same graph specialized to three operations. The prover replies, the verifier issues a challenge, or either party computes a function of earlier messages. Only the first two put messages on the shared inner transcript. Private inputs enter through the prover’s replies and the verifier’s coins.

### Execution and normalization

* **Direct execution** uses `Move.map` for independent statements and `Move.scan` for steps that depend on a carry. Both take a public capacity. A map prepares an ordered list from earlier messages and runs one body per item. A scan computes its active count once before the first iteration. Only active iterations request answers. An inactive iteration keeps the carry and supplies the specified neutral output.
* **[Normalization](protocols/proof/Normalize.lean)** reserves every possible reply and challenge. The prover fills an inactive reply with zeros up to its declared width without requesting a private input. The verifier checks the padding and issues every scheduled challenge on a complete run. Before each message arrives, `Normalized.project` uses the preceding messages to decide whether to keep it. The final decision checks both the padding and the active computation.

To compose a fixed schedule, take `(normalize proof).graph` and run the whole period with `runFlow`. Local computations stay in the graph. For example, when sixteen prover replies use the same list of statements, the prover prepares the list once. The verifier reconstructs it independently from the received messages. Each active reply still requests its own private input. Each challenge still requests fresh coins.

For a standalone run with a recorded history, [`runFixed graph provide inputs`](runtime/Fixed.lean) retains each pure binding and reuses it when the earlier messages agree through the point where the binding was defined. A changed prefix forces evaluation on the supplied messages. The [equivalence proofs](../security/Proofs/Protocols/Fixed.lean) cover the full history and effects, including supplied replies and aborts. Use `interactFixed` to supply a custom reply function. The flat `(normalize graph).protocol` remains available as a reference for replay. Running that list on its own loses sharing across replies.

The [batch example](../evidence/Examples/Rounds/Batch.lean) compares the projected challenge requests with the live requests and tests a transparent recursion wrapper. The normalizer assumes that both inner parties may see the entire earlier transcript. A missing message can block the rest of the fixed schedule. [`Normalized.reference_iff`](../security/Proofs/Protocols/Padding.lean) characterizes acceptance at the last verifier round. Live execution and the fixed schedule can differ on whether a failure yields zero or no decision. Keep independent attesters outside the normalized argument.

[Two-stage SPOT](../evidence/Examples/Rounds/Declaration.lean) illustrates three uses of the same round functions.

| Function | What fixes the rounds? | What does the verifier check? |
|---|---|---|
| `inner d` | The declared chain lengths determine one or two repetitions. | The policy and each required sample. |
| `padded` | Public bounds reserve two repetitions for every declaration. | The same checks. If only one is required, the second reply must be seven zero bits. |
| `wrapped` | `conceal` prepares the statement and `recurse` applies the outer argument. | The outer argument checks openings against the commitments and replays the padded decision using the issued challenges. |

The prover supplies the declaration in the first message. The public verification procedure derives the number of required repetitions from that message. In the wrapped example the first commitment covers the declaration itself. Passing it as a public input to `conceal` would reveal it. The test argument deliberately discloses all openings at the end.

### What does Core require?

The [normal protocol conditions](../security/README.md#normal-protocols) apply to the two-party input to recursion. With distinct parties, `Normalized.verifierRounds` proves the fixed challenge schedule. [`Normalize.period_replay`](../security/Proofs/Protocols/Normalize.lean) starts with a positive period verdict and proves that the original argument accepts the projected messages on the policy-approved declaration, even with arbitrary prover replies. [`Normalized.publicCoins`](../security/Proofs/Protocols/Recursion.lean) transfers conditional uniformity to the challenges in this projection. The [soundness reduction](../security/README.md#the-cost-of-padding) supplies private samples for unused challenges. Charge those samples and the work of the simulation to the source prover.

[VerifierRounds](protocols/proof/Recursion.lean) is a Lean proposition about a single list. It identifies the verifier's intermediate rounds as challenge requests of specified widths and the last round as a decision with no private request. [SPOT](../security/Proofs/Protocols/Recursion.lean) prepends two requests to the base argument's schedule. The caller still needs one public decision procedure across private choices, fresh randomness and a bound on verification work.

### What does the outer proof certify?

Choose a single public graph and bounds for all supported private inputs. The [graph transformations](protocols/proof/Graph.lean) take a two-party argument with one verdict. Its branches must be reproducible from earlier messages. A private choice can enter through a prover reply. Independent attesters stay outside the argument.

```python
fixed = normalize(inner)
hidden = fixed.conceal(private_coins, commit)
proof = hidden.recurse(outer)
whole = period(verifier, declaration, policy, proof, accounting)
runFlow(whole, ...)
```

Use `fixed.graph` in place of `proof` to test the padded argument on its own. Normalization reserves a position for each possible message and expands bounded loops. Local expressions stay shared across replies. No step here constructs a list of rounds.

`conceal` replaces each prover reply the inner verifier would read with a commitment. Before releasing the next challenge the verifier waits for all preceding commitments. For reply number $i$, the prover privately requests coins $r_i$ and computes $d_i = \mathrm{commit}(i,m_i,r_i)$. Inactive replies also get coins. The construction supplies the commitment function and must justify its randomness, hiding and binding.

The resulting graph exposes two groups of outputs and a check for the outer argument.

| Input | Contents | Who gets it |
|---|---|---|
| `statement` | Public inputs, then commitments and actual challenges in order | Both parties |
| `witness` | Each reply followed by its commitment coins | Prover |
| `check` | Recompute commitments, reconstruct the transcript and run the inner verifier | Both parties |

`recurse` calls `outer(statementSize, witnessSize, check)`. The outer argument returns a graph with separate statement and witness inputs. Each action waits for the full statement, directly or through an earlier action. [`pipe`](Dataflow.lean) passes just the result wires into the outer graph. [`foldM_pipe`](../security/Proofs/Dataflow.lean) proves that this has the same effects as running the graphs in sequence. Only the prover can read the witness, even through local bindings. The final verifier action reads the statement first and returns the verdict. The outer graph may have fixed loops. It must resolve any choices before composition.

These rules govern routing. A prover can still disclose an opening in a proof message, as the [transparent test argument](../evidence/Examples/Rounds/Disclosure.lean) does. The [privacy theorem](../security/README.md#privacy-through-recursion) specifies what a proof system must establish.

For an existing list of rounds, the [round interface](protocols/proof/Recursion.lean) accepts a `VerifierRounds` certificate. [`check_graph`](../security/Proofs/Protocols/Conceal.lean) proves equality of the two opening checks on every statement and witness. Equivalence of the complete executions remains open.

[Two lists with identical challenges](../evidence/Examples/Rounds/Composition.lean) can expose different numbers of commitments. Choose the graph and public bounds before reading private inputs. The [four-party period](../evidence/Examples/Rounds/Period.lean) keeps independent attesters outside this transformation.

## Compute accounting and SPOT

The parent fixes a batch before sampling. Each entry identifies a candidate bit and the stage-one blocks needed to justify it. PoUW receives the positions and can issue its own salt. SPOT checks the prerequisites. Both read the same declaration at input zero.

The compute check uses the finite construction `SPOT.Table`. It gives each possible challenge bit string one entry, indexed least significant bit first. Repeating an entry increases its probability. All selected parents see the same second challenge. Selecting a child twice produces two statements and counts once for detection.

[Compute accounting](protocols/accounting/compute/Compute.lean) fixes two public parameters. `minSurvivors` sets how many positions must retain all their prerequisites. `error` bounds the probability of overlooking a deficit. The built-in check uses one distinct position per first challenge and counts how often each child is selected. It rejects duplicate positions, empty prerequisites and empty refinements. The verifier must also recognize the design and its prerequisites from the declaration.

For a fixed design, [`computeWithSpot`](protocols/accounting/compute/Compute.lean) builds the SPOT argument and compute check together. [Lean proves](../security/Proofs/Accounting/Compute/Sampling.lean) that the certified design controls the actual proof, both challenge widths match and every possible sample fits. Reserve at least one proof slot and enough for the largest sample, counting repeated children. Only the SPOT argument needs normalization for recursion.

If the declaration determines the design, prove coverage for every eligible declaration and prove that the verifier checks that choice. Combining two arbitrary graphs in a period cannot establish that agreement. The [security argument](../security/README.md#compute-accounting-with-spot) explains the count and the separate cost of recovering the remaining computation.

In the [matrix example](../evidence/Examples/Rounds/Matrix.lean), each of four candidate bits depends on one tile with two multiply-adds. The target is three survivors. [Changing two outputs](../evidence/Examples/Rounds/Run.lean) while PoUW samples an unaffected tile gives six positive verdicts in eight SPOT sample pairs. An error limit of $3/4$ allows this design. A limit of $5/8$ rules it out. These numbers test the sampling rule. They give no estimate of the computation required for a multiplication.

## What to check

Run these commands from `experimental/` with Lean 4.34.0.

* `bash check.sh --core` builds this directory alone and replays its declarations.
* `bash check.sh --rounds` adds [composition checks](../evidence/Examples/Rounds/Composition.lean) and a [four-party period](../evidence/Examples/Rounds/Period.lean). The [input declarations](../evidence/Examples/Rounds/Matrix.lean) and [recorded provider](../evidence/Examples/Rounds/Run.lean) serve both direct and recursive SPOT.

The [period theorem](../security/Proofs/Period.lean) uses the Core runtime. The [matrix proof](../evidence/Examples/Agreement.lean) follows the direct period from its final decision to each check's actual inputs. The examples disclose openings and use recorded measurements. Freshness, authentic timing, transport and the security of the supplied proof system need separate justification.
