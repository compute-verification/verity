# Verity Core

## Writing a program

For a finite circuit, write [`Circuit.Program Op I O`](circuits/README.md#writing-a-circuit-program). It retains the graph, compact wiring and shared definitions needed for execution, indexing and serialization.

The underlying [`Dataflow.Program G Tag I O`](Program.lean) gives the semantics of all six forms. `G` chooses the gates and `Tag` chooses the annotations. The [Boolean network](../evidence/Foundations.lean) uses one definition for its execution, proof and structural queries.

```lean
def layer := fold 2 matmul |> named "layer"
def network (n : Nat) := fold n layer
```

| Form | Meaning |
| --- | --- |
| `.prim gate` | Apply a gate of the chosen basis. |
| `.ret refs` | Select an input wire for each output. |
| `.let p args rest` | Feed `args` to `p`. In `rest`, `Sum.inl` selects an original input and `Sum.inr` selects a result of `p`. |
| `.branch test yes no` | Choose one arm by testing a wire. Both arms have the same interface. |
| `.scan n step` | Repeat one body, carrying state and collecting one bundle per iteration. |
| `.annotate tag body` | Mark a region. Two uses of the same tag can mark different regions. |

Use `p ≫ q` for program composition and `p |> f` to apply a Lean function to a program. Use `fold` when only the final state of a scan matters. A name records a boundary for inspection. To share a value, reuse its output wire.

An annotation wraps one region. **Name** it for a query or **place** it for projection. Use `Empty` when there are no annotations. If both kinds occur, give each its own constructor and select the relevant one with `filterMapAnnotations`. A call named `"prover"` can run at the verifier. The [matmul example](../evidence/Proofs/Examples/Placement.lean) checks both interpretations. [Removing tags preserves direct evaluation](../security/Proofs/Foundations.lean). Moving a region can change communication.

[`Program.run`](Program.lean) evaluates the program directly. Its gate handler gives each gate a meaning and its test selects a branch. The bit runtime uses the same traversal, `runWith`, to record the tested wire. Neither needs to number the wires. Consumers that enumerate branch outputs or annotated interfaces derive the numbering for standard bundles.

[Execution laws](../security/Proofs/Foundations.lean) preserve the order of effects. In particular, evaluating a scan agrees with evaluating its explicit expansion. A scan stores its body once, even when the iteration count is large. Use `scanIndexed body` when the step varies by index. It builds the sequence explicitly.

| Operation | Takes | Returns |
| --- | --- | --- |
| [`scanIndexed`](Program.lean) | A program for each index | One program that runs the steps in order |
| [`unroll`](circuits/README.md#executing-and-unrolling-a-program) | A program and a complete sequence of decisions | The circuit along that path, including its decision gates |
| [`chain`](circuits/Growth.lean) | A circuit and the links between copies | A circuit and a map locating the final copy |

### Named wiring

Use the [finite circuit syntax](circuits/README.md#writing-a-circuit-program) to pass named
bundles between local programs. In the [read](../constructions/ForcedReads/Respond.lean),
the decoder and digest share the same encoding wires.

```lean
import verity.circuits.Notation

open Verity.Circuit Shape
open scoped Verity.Circuit.Program
variable {Op : Nat → Type} [GateCodec Op] {K E S B D : Shape}

def respond (decode : Program Op (sum K E) B) (hash : Program Op (sum S E) D) :
    Program Op (sum K (sum E S)) (sum B D) :=
  program (key, enc, challenge) do
    let block ← decode (key, enc)
    let digest ← hash (challenge, enc)
    return (block, digest)
```

The [masked product](../constructions/PearlPlus/Masked.lean) uses the same syntax
for matrices. [Read and multiply](../constructions/examples/ReadAndMultiply.lean)
composes the two programs and checks both responses after serialization.

### Local replacement

With a fixed placement, use [`Projection.run_stepHere_congr`](../security/Proofs/Projection.lean) to replace its body. After projection use `p.expand (LocalOp.expand lower)` and `run_local_expand`. Both laws require agreement on every incoming bit pattern and preserve the endpoint, including its continuation after each received bit. The [field addition example](../evidence/Constructions/Flock/Addition.lean) checks both laws and a refused delivery. Timing and work require separate proofs.

### Storing a wire map

In memory a [recorded call](circuits/README.md#looking-up-a-call) stores a count and a source function on each side. Use `call.inputs.count` for the arity and `call.outputs.get? j` to look up a single wire. Use `.toList` only when you need every wire.

For a known axis, [`Program.Wiring.write`](circuits/Wiring.lean) takes a source function, a bit budget and optionally a compact encoding with a proof that it denotes the function. The decoder accepts an explicit list or a closed index program and checks the selected domain. The [rotation example](../security/Proofs/Examples/Wiring.lean) checks 256 addresses once and leaves the other axes unchanged. The size budget bounds the emitted bits. Bound the cost of evaluating a supplied program separately before using the decoder on untrusted inputs.

## Message protocols

A [`Protocol A X Y`](protocols/Dataflow.lean) specializes [`Program`](Program.lean) to message wires. Its gates come from [`Instruction A WireFn`](Instruction.lean). One family of gates requests a result from an implementation of `A`. The other computes a pure function of already available wires. For example, SPOT computes a list of statements once. The capacity check reads its length and each proof reads its own statement.

The same wiring works for any gate basis. An operation `op : G I O` becomes a program with `.prim op`. Use `p.expand rule` to replace every gate with a program of the same interface.

```lean
open Verity.Dataflow
open scoped Verity.Dataflow.Program
universe u
variable {G : Type → Type → Type u} {Tag : Type}
local notation "D" => Program G Tag

def exchange {B C R T : Type} (commit : D B C) (challenge : D C R)
    (respond : D (B ⊕ R) T) : D B T :=
  (commit ≫ challenge).withInput ≫ respond
```

The response gets the initial input and the challenge. `Sum.inl b` selects an initial wire and `Sum.inr r` selects a challenge wire. Using one wire twice shares the value. Repeating a computation runs it twice. [The examples](../evidence/Examples/Rounds/Dataflow.lean) distinguish the two by counting requests.

### From a complete message to fixed ports

Once the protocol knows the expected count `n`, use
[`Verity.decodeExact`](protocols/Exact.lean) on a complete list of values.
The result is an optional function on the circuit's input indices.

```lean
decodeExact n xs = some f ↔ xs = List.ofFn f
decodeExact n xs = none   ↔ xs.length ≠ n
```

Order and repetition are preserved, including at width zero. On success
the function indexes one shared array. It needs no default value. Pair the
decoder with `List.ofFn` in the other direction.

The caller decides when a message is complete. An interrupted read might
resume. A prefix reader can leave a suffix for the next field. Apply
`decodeExact` only once those boundaries are known. A short or long
complete field fails before the fixed circuit runs.

| Concern | Owner |
| --- | --- |
| Exact element count | [Exact](protocols/Exact.lean) |
| Packing bits into bytes and checking unused bits | [Encoding](protocols/Encoding.lean) |
| Prefixes, message order and expected counts | The protocol |
| Meaning of a fixed input and checks on its values | The consuming program |

For example, the [shared Merkle verifier](../constructions/Common/MerkleCorrect.lean)
checks that an address fits before converting it to bits. It decodes a cap
of exactly `2^c` digests and a path of exactly `k` siblings. A concrete
hash scheme must also check each digest's byte width. These host-side
checks are outside the gate count of the fixed circuit.

### Implementing a backend

Use `execute` for a circuit run, `unroll` for branch advice and `traverse` for a custom interpreter. The [internal interpreter](Instruction.lean) specializes `runWith` to numbered operands. Its branch handler can inspect both arms so the runtime can determine who receives a decision. The [composition laws](../security/Proofs/Dataflow.lean) cover both the graph structure and the order of effects.

Projection and call indexing use an invertible [numbering](Wires.lean) to enumerate wires at a boundary. Standard bundles supply this automatically. The [named branch example](../evidence/Examples/Rounds/Dataflow.lean) uses `useful` and `response` as its two output names. Evaluation and normalization can use those names directly.

### Bit programs

A [bit program](circuits/Program.lean) specializes `Program` to explicit input, gate and output operations. Inputs supply bits, NAND computes a new bit, `branch` chooses an arm, and `scan` applies one body to a fixed number of items. Outputs refer to earlier wires. The [executable examples](../security/Proofs/Examples/Scan.lean) include parity, sharing a computed bit and reusing a scan body.

1. **Describe.** A compact [description](circuits/ProgramCode.lean) names wires by index. Definitions can use earlier definitions, with index zero naming the most recent. A scan names its body once, supplies initial carry wires, and reads consecutive groups of items. The first results update the carry. Remaining results are collected in order. Empty carry gives a map.
2. **Link.** `Description.link` checks wire indices, branch results, arities and scan ranges, then returns a graph. The main body starts with the constants zero and one and emits its outputs explicitly. `U F.encode x` takes the binary description of $F$ and the input $x$ separately. `U_encode` proves that encoding a description and passing it to `U` gives exactly `Description.run`, including failures.
3. **Run.** `start` folds the graph, pausing at each input or output. An interactive run resumes on a matching event. A closed run supplies only external input and consumes it exactly. Both record the same kind of history. [Earlier gates, tests and messages survive resumption](../security/Proofs/Program.lean).

`F.execute x` returns the circuit and trace on input `x`. `F.unroll d` returns the circuit along the path specified by the decisions `d`. [Unrolling the decisions of a successful execution recovers its exact circuit](../security/Proofs/Unroll.lean), including repeated tests, every output gate and the nested calls reached. A complete path can exist even when no input follows it.

For a finite circuit program, [`Program.deserialize p.serialize = some p`](circuits/README.md#saving-a-program) recovers its wiring, branches, scans and annotations. The [execution theorem](../security/Proofs/Structured.lean) applies directly to the restored program.

For static NAND programs, [`buildIndex`](circuits/Index.lean) indexes gates and calls without expanding scans. [`buildIndex_correct`](../security/Proofs/Index.lean) proves that compact indexing recovers the executed NAND inputs, output wires and output bits. `gate_correct` covers individual lookups, including indices past the end. The index rejects branches. Use `unroll` with advice to resolve them. [Compact circuit files](circuits/README.md#saving-a-circuit) can store wide call interfaces in blocks.

The program bits include constants specified by the program, wiring and loop counts. For [local complexity](../security/Definitions/README.md#local-complexity-of-one-trace), fix the description before measuring any input. Each NAND, reached conditional and output bit costs one unit. Parsing, linking and traversing static wiring have no separate charge. This is a logical work model. Estimating interpreter or hardware overhead requires calibration.

### What a conditional costs

Consider [choosing between two computations](../evidence/Examples/Rounds/Dataflow.lean) when one private input is unavailable. The interpreters handle the same choice differently.

* [Program](circuits/Program.lean). Execute only the chosen arm. Record which wire controlled the choice. Returning a wire twice reuses its value.
* [Protocol](runtime/Runtime.lean). Deliver the one-bit decision to the parties in either arm. Only the chosen arm makes requests. A missing or malformed selector disables both arms. Independent work continues. The caller supplies the delivery callback. It sees the decision and must respect its recipient list.

For a loop of at most $n$ iterations, `repeatWhen` takes one enable bit per position. If the intended count is $k$, the caller checks $k \le n$ and derives each bit as $i < k$. The [composition laws](../security/Proofs/Dataflow.lean) prove the resulting Boolean state equals $k$ iterations. If the prover supplies the bits, the verifier still needs to check their relationship to the claimed count. In a protocol, observing these decisions can reveal $k$.

The security model quantifies over [prover graphs](circuits/Program.lean) for a supplied gate basis. The fixed reference program for local complexity uses NAND. A protocol action may still call a high-level Lean function. Counting actions says nothing about its NAND cost.

## Where values are available

The author specifies where each placed call runs. [Projection](Projection.lean) arranges one transfer per remote argument position on entry, in interface order, even if the body ignores the argument. Using one argument twice shares its local copy. Passing the same remote source in two positions requests two transfers. Naming a local calculation has no effect. The input and output maps specify where initial values originate and where results are required.

```lean
def placed {L B C R T : Type} (p v : L)
    (commit : Program G L B C) (challenge : Program G L C R)
    (respond : Program G L (B ⊕ R) T) : Program G L B T :=
  (place p commit ≫ place v challenge).withInput ≫ place p respond
```

When the verifier also has a private input, use
[`commitChallengeRespond`](protocols/Composition.lean). The verifier receives
the commitment before issuing its challenge, even when the challenge depends
only on private coins. The [arithmetic example](../constructions/Common/Exchange.lean)
keeps the useful output on the prover and delivers the response to the verifier.

| Layer | Operation | Guarantee |
| --- | --- | --- |
| [Projection](Projection.lean) | `project? inputs outputs g` | Compile one program per location. Keep every declared crossing, including repeated and ignored inputs. |
| [Communication](runtime/Endpoint.lean) | `Endpoint.step?` | One matching pair advances together. The receiver gets the offered value. All other endpoints stay put. Silence takes no step. |
| [Execution](runtime/Endpoint.lean) | `Endpoint.executePrefix` | Record each successful transfer. Return the completed prefix and the remaining endpoints. |

Start each endpoint with `Projection.startAt`. To supply a late input, place its producer elsewhere and make the request a dependency. The [adaptive example](../evidence/Examples/Rounds/Dataflow.lean) shows that the service waits even if the worker is replaced.

For a global prefix `t`, `Endpoint.traffic l t` is the ordered local transcript at `l`. Given its initial endpoint and this transcript, `Endpoint.next?` returns the next offer, wait or result. An inconsistent transcript fails. The [prefix theorem](../security/Proofs/Rendezvous.lean) identifies this answer with the head of the actual continuation, even after a refusal. A running endpoint can keep that continuation directly.

The compact history `Endpoint.history l t` records incoming values and one marker per completed send. Dropping the markers loses progress. A verifier has received the same commitment just before and just after releasing its challenge.

A protocol specifies the exchanges at the party boundary. For hardware bounds, quantify over [all admissible implementations](../security/Proofs/HARDWARE.md) of the required behavior. For example, a party may serve two reads from one cached copy or make two internal transfers.

### Who knows the choice?

A party needs to learn a choice by the time its behavior diverges. For example, a verifier may request an opening only on one branch. The prover needs the selector before deciding whether to reply. A clock that reports independently has no reason to receive it.

`project?` checks a raw branch conservatively. Both arms must be local to the guard. For a distributed choice, first wire the selector to the locations that need it. Then `Projection.branch` combines the two projected arms. Each location supplies a local selector wire or a proof that its two programs are equal. A shared prefix can precede the choice. The merge itself sends nothing.

[`run_branch`](../security/Proofs/Projection.lean) preserves the effects of the chosen local arm. If all supplied selectors agree, `start_branch` identifies the entire network with the selected projection. The caller must establish agreement. This matters when a dishonest sender could distribute conflicting bits.

### Which delivery orders are legal?

The program fixes order at each endpoint. The [runtime](runtime/Endpoint.lean) takes a sequence of sender choices. For each choice, the sender supplies the recipient and value. The recipient must be ready for that sender. A partial run returns both the deliveries and the remaining endpoint programs.

For fixed inputs and total honest endpoints, [`project_execute_iff`](../security/Proofs/Rendezvous.lean) characterizes complete runs in both directions. At every location the subsequence of sends and receives must match the program exactly, including repeated values. This condition suffices, and the final outputs agree with direct evaluation. Independent pairs may interleave. No scheduler is part of `Program`.

[Transmission](runtime/Transmission.lean) lowers an endpoint to smaller transfers.
`transmit` pairs an encoder with a reader. For variable reply formats,
`readFrames` uses a reader per incoming message and `answerTo` derives the
other party’s order from the same public request. The reply function sees
the actual incoming symbols. [The laws](../security/Proofs/Transmission.lean)
cover complete deliveries, interruption inside a message and splitting
outgoing messages into individual symbols. Readers must recover exactly
one intended message before continuing.

[Checked challenges](protocols/proof/Challenges.lean) wrap two bit endpoints.
`openChallenges` requests each reply bit and sends an opening with each challenge.
`checkChallenges` reads the complete opening before checking it. A truncated opening
leaves the prover waiting. A failed check stops it. Use `incoming` for the
bits actually delivered. `fromInputs` replays those bits assuming all local
sends succeeded, so replay alone cannot detect a refused final send.

The [two-commitment example](../evidence/Examples/Rounds/Dataflow.lean) makes one verifier computation consume both commitments and return two challenges. Each commitment crosses once. Two separate computations requesting the same two remote wires cause four commitment deliveries. Use an explicit local copy to share a received value across calls.

## How parties compose

A graph names the arguments of each operation at `letOp` and chooses its outputs at `ret`. Use `compute` for a pure function of earlier wires. For example, checking that two replies agree takes no input from either party and adds no message to the transcript.

| In `Protocol A X Y` | What a call to `A` does |
| --- | --- |
| `Local I` | Run a function at its assigned party. The function can request an input of type `I party α` and use the answer of type `α` with its earlier wires. |
| `Send I p v R` | Exchange a message. Party `p` computes a reply labeled by `R` or party `v` forwards a challenge of the specified width. |

The operation determines [placement](protocols/Composition.lean). [`Protocol.lower_turns`](../security/Proofs/Protocols/Replies.lean) proves that choosing a reply encoding preserves the order, input count and owner of every operation. A rejected encoding can still stop a run early.

For example, a local `compute` that copies a bit always returns that bit when it is present. A prover asked to copy the bit receives it and decides what to send back. The [security model](../security/Properties/Execution.lean) allows either bit, a malformed message or an abort. This distinction applies even when the prover requests no private input.

A dependency releases a message even when the function ignores its contents. In [two-stage SPOT](protocols/proof/SPOT.lean) the verifier receives the commitment before issuing the challenge. The challenge function forwards the supplied bits if their length matches the public width. A missing or malformed answer aborts the dependent rounds.

[Composition](protocols/Composition.lean) gives each child access to the parent inputs and its own earlier messages. `parallelChecks` takes one turn per unfinished child in order. An indexed family contributes its individual steps. A conditional takes one turn including the selected arm, so siblings stay outside its decision. Results arrive in completion order. `allChecks` requires each result to come from the verifier and combines them with AND. If the result comes from a pure expression or has no single known owner, [pass it to the verifier](../evidence/Examples/Rounds/Batch.lean) for a decision.

For a two-party exchange, name the messages consumed by the check and write the check once. [Pearl+](../constructions/PearlPlus/Protocol.lean) labels the prover's replies `ticket` and `opening`. [Forced reads](../constructions/ForcedReads/Protocol.lean) labels each commitment, index, digest and opening. Pearl+ [projects its placed graph](../constructions/PearlPlus/Exchange.lean) for direct execution. Erasing placement with `expand Placed.body` gives the operations used by the deployed check and recursion.

- `Protocol.live messages test` checks the replies in their native format.
- `Protocol.fixed messages test width` assigns each reply label a public bit width. The graph keeps its original inputs.

The graph fixes the dependencies in both cases. Every verifier challenge checks its specified width. For a fixed interaction, `Protocol.direct` enforces the exact reply widths during live execution. [Normalization](#recursion) reserves the whole schedule. If the widths are public upper bounds, first apply `expand (implement Protocol.bounded)` to encode the length and check the delimiter. The [paired examples](../constructions/examples/Recursion.lean) test both interpretations. The memory and network attesters keep their own inputs.

The [private example](../evidence/README.md#private-declarations) uses two fresh two-bit challenges. The first selects a chain and the second selects a group of copies within it. [Batch.grouped](protocols/accounting/compute/Compute.lean) assigns each child to one group. An ideal checker stores the private layout and intermediate values, then checks every selected child. The verifier sees two receipts, the challenges and the decision. Implementing that check privately with a proof remains open.

A function sees only its arguments. A party can remember every message it has received in every child. When reasoning about a prover, check what it already knows across the entire composition.

## Which values does a check use?

The parent supplies the message that fixes the statement. [`onStatement`](protocols/Dataflow.lean) applies a pure selector to the first dependency and passes the result and remaining messages to the check. A malformed statement gives zero. An absent message aborts the dependent round. Two checks using the same selector on the same message get the same result even when their samples differ.

For example, the [matrix period](../evidence/Examples/Rounds/Period.lean) supplies the memory attester's table once, before either memory challenge. PoUS and PoUB read that table at input zero. The verifier compares its commitments with the operand commitments in the declaration. The attester never needs the full declaration. This example exposes the table contents.

## What the runtime supplies

For a placed program, [project](Projection.lean) first. The [endpoint runtime](runtime/Endpoint.lean) starts each location with its own inputs and matches sends with receives. The sender determines the recipient and value.

For gate-only circuits, [`Program.evaluate` and `Program.endpoints`](runtime/Circuit.lean)
compute a gate's value before handing its output to the next operation.
Reading the same result twice in a scan would otherwise recompute the entire
prefix twice. The compiler uses `run_eq_evaluate` for pure evaluation when this
module is imported. `endpoints_eq` identifies the projected endpoints, including
their send and receive continuations, with the reference execution.

[`runFlow`](runtime/Runtime.lean) evaluates the whole message graph for comparison. The [distributed examples](../evidence/Examples/Rounds/Parties.lean) compile it before any party requests an input. Each task runs its own projected code. A zero-capacity channel connects the two endpoints of one crossing. The task launcher waits for completion and reads the declared outputs.

The examples place the initial statement, pure expressions, selectors and final results at the verifier. This is an explicit choice for these fixtures. Any argument to such an expression is disclosed to the verifier. Keep computations on private data at their owner. The compiler checks the allowed readers before sharing a selector with the parties in its arms. Invalid selectors disable both arms. A disabled edge sends nothing.

The private request fixes **what** the party needs. The provider supplies the answer **when** the round runs. Lean checks that the request belongs to the party and that the answer has the type the function expects. The provider receives the request alone. It can sample fresh bits, return retained data or report a measurement.

For a timed memory read, the prover requests its store. Its function uses the address message to select the word. Once the reply arrives, the attester requests the elapsed time for that read. The address changes with the challenge. The requests stay fixed.

An absent dependency suppresses the private request. Other declared inputs can still cross their edges. A missing answer or an aborted computation leaves that message absent. Independent rounds continue. A one-bit verdict of zero is a completed message. An empty message is also present, but cannot be a verdict.

`Message` is a list of bits. The [encoding helpers](protocols/Encoding.lean) pack fixed-width words for concrete examples. A verifier [combines the labelled results](protocols/Composition.lean) only if each belongs to it. [Lean proves](../security/Proofs/Protocols/Composition.lean) that every selected result must be exactly `[true]` for the conjunction to return one.

### What Lean checks

The tests compare verdicts and per-party requests with the reference evaluator. The [branch laws](../security/Proofs/Projection.lean) apply to projected programs. A proof that the IO implementation preserves every legal prefix and its observations remains open. In particular, the reference log records a skip when any argument is missing. [Two input wires](../evidence/Proofs/Examples/Placement.lean) suffice to prove that this aggregate observation can lose information. The tests use local tasks and assume providers return a value or absence.

The [security experiment](../security/Properties/Execution.lean) runs `interactFlow` with arbitrary prover replies. [Lean proves](../security/Proofs/Protocols/Execution.lean) that the resulting deliveries reproduce the graph result. [Composition](../security/Proofs/Protocols/Composition.lean) recovers the log for each child even when the number of turns depends on the declaration.

## What each component supplies

| Component | Responsibility |
| --- | --- |
| [Circuit description](circuits/README.md) | Name subcircuits and their inputs and outputs in a growing declaration |
| [Commitment functions](protocols/proof/SPOT.lean) | A construction supplies the function. A parent can pass one result to several checks. |
| [Policy](protocols/policy/Inference.lean) | Check the proposed inference blocks against the policy parameters |
| [SPOT](protocols/proof/SPOT.lean) | Select parents, obtain the stage-two commitments, then select children and prove one statement per child |
| [Recursion](protocols/proof/Recursion.lean) | Commit to prover replies visible to the verifier and check openings against the issued challenges |
| [Compute accounting](protocols/accounting/compute/Compute.lean) | Check coverage and recognition of the design, then combine them with the supplied check on nominated positions |
| [Nominations](protocols/accounting/compute/Nominations.lean) | Recognize queried subcircuits and check that their nonempty output lists are distinct |
| [Ticket and opening](protocols/accounting/compute/Ticket.lean) | Issue a salt, receive the ticket, then sample and check an opening |
| [Memory accounting](protocols/accounting/Attestation.lean) | Supply the same store to both probes and compare it with the declaration at the verifier |
| [PoUS](protocols/accounting/memory/PoUS.lean) | Check timed reads at the memory attester and report one bit |
| [PoUB](protocols/accounting/memory/PoUB.lean) | Obtain a pass receipt before challenging a position, then check the opening and timing |
| [Network accounting](protocols/accounting/Attestation.lean) | Compare the attester's traffic report with the declaration |

## Two-stage SPOT

1. The [partition](circuits/Partition.lean) assigns each gate in scope to a parent and one of its children. The declared circuit supplies the wiring. The protocol needs only the block indices and the number of children per parent.
2. The [sampling design](protocols/proof/Sampling.lean) selects parents, then selects one list of children across those parents. It can use a table or compute the list directly from the challenges.
3. [SPOT](protocols/proof/SPOT.lean) orders the commitments and challenges. It encodes each selected child as one statement and passes the statements to the supplied argument.
4. [Coverage](../security/Definitions/Protocols/SPOT.lean) bounds the probability that selection succeeds and checks no incorrect child when the set of incorrect parents satisfies an application-supplied condition. The proof specifies the distribution of the challenges.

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

Write `.prover label request f` or `.verifier (request,width)` for the sender. A send and its scheduled slot share one representation. Branches and argument wires determine when the send runs and what it reads. The scheduler derives the activation condition and how to read those arguments from the public prefix.

[`Normal p v g`](../security/Properties/Recursion.lean) is a proposition about the executable graph. On a normal graph, [the sender identifies every challenge](../security/Proofs/Protocols/Recursion.lean) once the final verdict is excluded. In `Protocol (Send I p v R) X Y`, the reply label defaults to a bit width. A challenge forwards the input supplied to `v` after its dependencies arrive. Both parties can recompute pure expressions on the public wires.

[PublicCoins](../security/Definitions/Protocols/Recursion.lean) concerns the distribution of runs. [The same graph](../evidence/Proofs/Examples/Recursion.lean) forwards a uniform bit or a constant bit depending on its input supply. Only the uniform experiment satisfies the condition with an empty history.

### Implementing an operation

Use `g.expand (implement rule)` to replace each operation by a graph with the same ports. The graph returns a wire to its caller. Its transcript records what the parties exchange.

```lean
def rule : ∀ {k}, Op k → Protocol (Send Input "P" "V") (Fin k) Unit
  | _, .echo => Protocol.challenged (.challenge,1) .send 1 echo

def inner := load ≫ (node ≫ node).expand (implement rule) ≫ done
```

In the [checked example](../evidence/Proofs/Examples/Privacy.lean), `load` supplies an operand by private reply. Each node receives a one-bit verifier challenge. The same function `echo` returns the useful operand and its XOR with the challenge. The prover answers a unit request `.send` and sends the second result. Replay checks that result even if the final verdict ignores the useful wire. A wrong-width result sends zeros of the advertised width and fails replay. Withholding the unit input can still block the protocol.

After concealment the order is

```text
commit(operand) → challenge₁ → commit(response₁) → challenge₂ → commit(response₂) → outer proof
```

The first commitment precedes both challenges. If the operand came from a request *after* the challenge, proving correctness on a fixed challenge sequence would give no such ordering. Establishing what a dishonest prover knew at release also requires a security argument about the commitments. A final response goes into the public statement, with its opening kept private.

[`expand_comp`](../security/Proofs/Dataflow.lean) is an equality of graphs. [`Program.expand`](Program.lean) preserves sharing and branch structure. [`replay_expand`](../security/Proofs/Protocols/Normalize.lean) lifts one replay law per operation, and [`TotalReplies.expand`](../security/Proofs/Protocols/Replies.lean) lifts one availability law per operation. The example uses a verifier that can recompute the response. A cheaper check, another encoding or a proof about resource use needs its own rule or theorem.

### Execution and normalization

* **Direct execution** uses `Protocol.mapActive` for independent statements and `Protocol.scanActive` for steps that depend on a carry. Both take a public capacity. A map prepares an ordered list from earlier messages and runs one body per item. A scan computes its active count once before the first iteration. Only active iterations request answers. An inactive iteration keeps the carry and supplies the specified neutral output.
* **[Normalization](protocols/proof/Normalize.lean)** reserves every possible reply and challenge. The prover fills an inactive reply with zeros up to its declared width without requesting a private input. The verifier checks the padding and issues every scheduled challenge on a complete run. Before each message arrives, `Normalized.project` uses the preceding messages to decide whether to keep it. The final decision checks both the padding and the active computation.

Choose how to run the [same inner graph](../constructions/examples/Recursion.lean).

```lean
let direct := inner |> Protocol.direct
let fixed  := inner |> normalize
let proof  := inner |> recurse blinding commit outer
```

`direct` follows the selected branch. `fixed` is a `Protocol` that runs every scheduled slot and checks the full transcript. `proof` is an `Except String (Protocol (Local I) (Fin n) Unit)`. Compilation rejects equal prover and verifier identities or an outer argument that fails the scope check. Run any resulting graph with `runFlow` or compose it into a period.

Core runs `Protocol` directly. Some Flock proofs still refer to messages by number. For these proofs the [reference model](../evidence/Reference/Round.lean) represents a fixed sequence of turns as a `RoundList`. The [numbering function](../evidence/Reference/Schedule.lean) handles a subset of protocols. The [comparison theorem](../evidence/Proofs/Reference/Bridge.lean) identifies the runs when numbering succeeds.

The [numbered interpreter](../evidence/Reference/Fixed.lean) and its [equivalence proofs](../evidence/Proofs/Reference/Fixed.lean) remain in evidence for comparison with earlier fixed transcripts.

The [batch example](../evidence/Examples/Rounds/Batch.lean) compares the projected challenge requests with the live requests and tests a transparent recursion wrapper. The normalizer assumes that both inner parties may see the entire earlier transcript. A missing message can block the rest of the fixed schedule. [`Normalize.graph_iff`](../security/Proofs/Protocols/Normalize.lean) characterizes acceptance at the last verifier round. Live execution and the fixed schedule can differ on whether a failure yields zero or no decision. Keep independent attesters outside the normalized argument.

[Two-stage SPOT](../evidence/Examples/Rounds/Declaration.lean) illustrates three uses of the same round functions.

| Function | What fixes the rounds? | What does the verifier check? |
|---|---|---|
| `inner d` | The declared chain lengths determine one or two repetitions. | The policy and each required sample. |
| `padded` | Public bounds reserve two repetitions for every declaration. | The same checks. If only one is required, the second reply must be seven zero bits. |
| `wrapped` | `conceal` prepares the statement and `recurse` applies the outer argument. | The outer argument checks openings against the commitments and replays the padded decision using the issued challenges. |

The prover supplies the declaration in the first message. The public verification procedure derives the number of required repetitions from that message. In the wrapped example the first commitment covers the declaration itself. Passing it as a public input to `conceal` would reveal it. The test argument deliberately discloses all openings at the end.

### What does Core require?

The [normal protocol conditions](../security/README.md#normal-protocols) apply to the two-party input to recursion. [`Normalize.period_replay`](../security/Proofs/Protocols/Normalize.lean) starts with a positive period verdict and proves that the original argument accepts the projected messages on the policy-approved declaration, even with arbitrary prover replies. [`Normalized.publicCoins`](../security/Proofs/Protocols/Recursion.lean) transfers conditional uniformity to the challenges in this projection. The [soundness reduction](../security/README.md#the-cost-of-padding) supplies private samples for unused challenges. Charge those samples and the work of the simulation to the source prover.

[`challenge_issued`](../security/Proofs/Protocols/Recursion.lean) identifies the bits returned at a reached verifier request. `spot_schedule` and `liveTicketAndOpening_schedule` expose the actions in the two constructions. The caller must still justify uniformity given the entire history before release.

### What does the outer proof certify?

Choose a single public graph and bounds for all supported private inputs. The [graph transformations](protocols/proof/Recursion.lean) take a two-party argument with one verdict. Its branches must be reproducible from earlier messages. A private choice can enter through a prover reply. Independent attesters stay outside the argument.

Both transforms use [`Normalize.schedule`](protocols/proof/Normalize.lean). It derives the ordered slots and final test from the graph. `normalize` wires each slot to the preceding messages. `recurse` needs the distinction between replies and challenges to decide which messages to commit. It uses those same slots before their roles are erased by compilation to party actions.

Each reply reads the unsealed prefix. [`prepareSlots_eq`](protocols/proof/Normalize.lean) justifies sharing lazy local computations within that prefix. Different replies can recompute work. Include prefix reads and recomputation in any cost estimate.

Inside `recurse`, `conceal` replaces each prover reply the inner verifier would read with a commitment. Before releasing the next challenge the verifier waits for all preceding commitments. For reply number $i$, the prover privately requests blinding randomness $r_i$ and computes $d_i = \mathrm{commit}(i,m_i,r_i)$. Inactive replies also get fresh randomness. The construction supplies the commitment function and must justify its randomness, hiding and binding.

The resulting graph exposes two groups of outputs and a check for the outer argument.

| Input | Contents | Who gets it |
|---|---|---|
| `statement` | Public inputs, then commitments and actual challenges in order | Both parties |
| `witness` | Each reply followed by its blinding randomness | Prover |
| `check` | Recompute commitments, reconstruct the transcript and run the inner verifier | Both parties |

`recurse` calls `outer(statementSize, witnessSize, check)`. The outer argument returns a graph with separate statement and witness inputs. Each action waits for the full statement, directly or through an earlier action. [`≫`](Program.lean) passes just the result wires into the outer graph. [`run_seq`](../security/Proofs/Foundations.lean) proves that this has the same effects as running the graphs in sequence. Among outer actions, only the prover can read the witness, even through local bindings. The final verifier action reads the statement first and returns the verdict. The outer graph may contain any fixed number of steps. It must resolve any choices before composition.

A missing statement field [suppresses every outer action](../security/Proofs/Protocols/Scope.lean). The verifier observes one skip for each of its turns. A prover with a complete statement can still disclose an opening in a proof message, as the [transparent test argument](../evidence/Examples/Rounds/Disclosure.lean) does. The [privacy theorem](../security/README.md#privacy-through-recursion) specifies what a proof system must establish.

[`relation_iff`](../security/Proofs/Protocols/Conceal.lean) specifies what a successful opening check means. The committed replies and challenges reconstruct a canonical transcript, and its active projection passes the source verifier.

[Two lists with identical challenges](../evidence/Examples/Rounds/Composition.lean) can expose different numbers of commitments. Choose the graph and public bounds before reading private inputs. The [four-party period](../evidence/Examples/Rounds/Period.lean) keeps independent attesters outside this transformation.

## Compute accounting and SPOT

The parent fixes a batch before sampling. Each entry identifies a candidate bit and the stage-one blocks needed to justify it. The supplied check receives the positions and can issue its own salt. SPOT checks the prerequisites. Both read the same declaration at input zero.

The compute check uses the finite construction `SPOT.Table`. It gives each possible challenge bit string one entry, indexed least significant bit first. Repeating an entry increases its probability. All selected parents see the same second challenge. Selecting a child twice produces two statements and counts once for detection.

[Compute accounting](protocols/accounting/compute/Compute.lean) fixes a public `Threshold`. `minSurvivors` sets how many positions must retain all their prerequisites. `error` bounds the probability of overlooking a deficit. The built-in check uses one distinct position per first challenge and counts how often each child is selected. It rejects duplicate positions, empty prerequisites and empty refinements. The verifier must also recognize the design and its prerequisites from the declaration.

For a fixed design, [`computeWithSpot`](protocols/accounting/compute/Compute.lean) builds the SPOT argument and compute check together. [Lean proves](../security/Proofs/Accounting/Compute/Sampling.lean) that the certified design controls the actual proof, both challenge widths match and every possible sample fits. Reserve at least one proof slot and enough for the largest sample, counting repeated children. Only the SPOT argument needs normalization for recursion.

If the declaration determines the design, prove coverage for every eligible declaration and prove that the verifier checks that choice. Combining two arbitrary graphs in a period cannot establish that agreement. The [security argument](../security/README.md#compute-accounting-with-spot) explains the count and the separate cost of recovering the remaining computation.

In the [matrix example](../evidence/Examples/Rounds/Matrix.lean), each of four candidate bits depends on one tile with two multiply-adds. The threshold is three surviving positions. [Changing two outputs](../evidence/Examples/Rounds/Run.lean) while the product check samples an unaffected tile gives six positive verdicts in eight SPOT sample pairs. An error limit of $3/4$ allows this design. A limit of $5/8$ rules it out. These numbers test the sampling rule. They give no estimate of the computation required for a multiplication.

## Shared list mathematics

* [`List.locate`](math/Blocks.lean) takes block lengths and a zero-based position. Use `List.locate_eq_some_iff` to go between a global position and a block with an offset. Empty blocks retain their indices. Positions at or beyond the total length return `none`.
* [`List.sumBy`](math/Sums.lean) sums a natural number for each occurrence in a list. Use `List.sumBy_comm` to exchange two sums and `List.sumBy_flatMap` to sum over a concatenation. [`hits.sumBy`](../security/Proofs/Finite.lean) applies this arithmetic to events in a finite experiment.

## What to check

Run these commands from `experimental/` with Lean 4.34.0.

* `bash check.sh --core` builds this directory alone and replays its declarations.
* `bash check.sh --rounds` adds [composition checks](../evidence/Examples/Rounds/Composition.lean) and a [four-party period](../evidence/Examples/Rounds/Period.lean). The [input declarations](../evidence/Examples/Rounds/Matrix.lean) and [recorded provider](../evidence/Examples/Rounds/Run.lean) serve both direct and recursive SPOT.

The [period theorem](../security/Proofs/Period.lean) applies directly to the graph. The [matrix proof](../evidence/Examples/Agreement.lean) follows the fixed comparison fixture from its final decision to each check's actual inputs. The examples disclose openings and use recorded measurements. Freshness, authentic timing, transport and the security of the supplied proof system need separate justification.
