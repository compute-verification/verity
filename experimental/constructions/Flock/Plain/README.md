# Plain Flock as one program

Start at [`flock S`](Protocol.lean). The public constraint system `S` fixes
the wiring. The prover supplies a table and salts. The verifier supplies
link points and two sets of challenges. Its output is one bit.

Read [`plain` and `repetition`](Session.lean) for the order of play. The
prover commits once. After receiving the cap, the verifier releases the
link points. Each party computes its own link claims. The repetitions
share the cap, table and initial tree. Each gets its own challenges and
later salts. The prover keeps the queried rows and paths local until both
repetitions finish. The verifier checks **both** reductions and **both**
openings against the original cap.

| Phase | What the parties carry forward |
| --- | --- |
| [Zerocheck](Reduce.lean) | Evaluations of the two matrix products and the table, with a product check |
| [Lincheck](Lincheck.lean) | One claim about the table, with the verifier's own folded row check |
| [Ring switch](Reduce.lean) | One batched claim about packed words, including the public links |
| [Opening](Opening.lean) | A residual word, claims and caps at each level, and the private answers to the queries |
| [Verification](Protocol.lean) | The residual equations and the salted Merkle path checks |

## Where to make changes

* [FlockTyped](../../FlockTyped/) defines the arithmetic and the checks as
  ordinary functions. [Parameters](Parameters.lean) supplies F128, the skip
  domain and the deployed HM96/SHA-512 scheme with 192-byte salts.
* [Rounds](Rounds.lean), [Reduce](Reduce.lean) and [Level](Level.lean)
  specify who computes each value and when it crosses the boundary.
  `descend` wires a shrinking table through a public number of steps.
  `levels` follows [the schedule](../../FlockTyped/OpeningSchedule.lean).
  A level's type fixes its query count, row width and path depth.
* Core owns [layouts](../../../verity/Layout.lean), [named
  wiring](../../../verity/Named.lean), [projection](../../../verity/Projection.lean)
  and [endpoint execution](../../../verity/runtime/Endpoint.lean). Placement
  determines delivery. Names let a reader find a phase in the graph.
  An identity placed at the verifier receives a message before the next
  challenge, even when the arithmetic check happens later.

## Checks

From `experimental/` with Lean 4.34.0, select one command. Each includes the
checks above it.

```sh
bash check.sh --flock-plain
bash check.sh --flock-plain-run
bash check.sh --flock-plain-e2e
```

1. The [Lean proofs](../../../evidence/Proofs/Flock/Plain/) check the session
   composition laws, the lincheck rounds at every depth and the two resulting
   claims. `repetition_eq` assumes the four phase laws. `plain_eq` uses the
   repetition law twice. [Delivery](../../../evidence/Proofs/Flock/Plain/Delivery.lean)
   relates a cached reading of Core's delivery plan to the projected endpoints,
   including refused deliveries, given successful projection.
2. The [small tests](../../../evidence/Constructions/Flock/Plain/) connect
   projected Boolean peers at all nine cuts of an eight-bit exchange and
   corrupt the second answer. F128 lincheck tests compare both claims, the
   verdict and every planned bit against the reference at 64, 128 and 256 entries.
3. The [full test](../../../evidence/Constructions/Flock/Plain/Full.lean) runs
   the placed graph in one process on 4,096 blocks of 1,024 bits. Each block
   constrains wire 3 to `(wire 1 XOR wire 4) AND wire 2`. A public link fixes
   wire 0. Each repetition uses three opening levels with 218, 106 and 53
   queries. For each answer the test requires the original verifier to pass
   and then to reject after one salt bit changes. The deterministic challenge
   and salt streams are test fixtures. Allow several minutes for this check.

[Projection](Projection.lean) supplies the port orders for the public loops.
The native tests also require Core to construct the network for each
dimension from 22 through 35. This checks that the whole program projects.
The large run evaluates Core's program directly. Executing the full
exchange as two communicating endpoints is a separate performance test.
The program uses fixed-width typed messages. Equivalence to the deployed
byte protocol, all remaining phase laws, and transfer of the existing
security theorems to this program remain open.
