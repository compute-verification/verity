# Plain Flock as one program

Start with [Session.lean](Session.lean). Read `plain` first. The prover commits
once, the verifier releases link points, and each side computes its own links.
Both repetitions use the same table and cap. Each has a salt input and its
own challenges. The prover answers the two requests after both repetitions.
The verifier requires both checks and both answers to pass.

In `repetition`, zerocheck feeds lincheck, then ring switching and opening.
Keep the parties' local results separate. The verifier must compute its own
claim even if the honest values agree. Only [lincheck](Lincheck.lean) is
concrete here. The caller supplies the other phases and commitment operations.

## What belongs where

* Core supplies [typed layouts](../../../verity/Layout.lean), [named
  wiring](../../../verity/Named.lean), [projection](../../../verity/Projection.lean)
  and [endpoint execution](../../../verity/runtime/Endpoint.lean). A placement
  determines what crosses the party boundary. A call name is for inspection.
* [FlockTyped](../../FlockTyped/) supplies the table arithmetic, reference
  prover and verifier. [Field.lean](../Field.lean) fixes the order of F128
  bits for both the addition example and lincheck.
* [Rounds.lean](Rounds.lean) determines who runs each function and when.
  The prover folds both tables together and keeps its received challenge for
  the final point. Reading the verifier's copy again would send it twice.
  [Endpoints.lean](Endpoints.lean) gives the initial and final owners.
* The [proofs](../../../evidence/Proofs/Flock/Plain/) use the same wiring
  lemmas at every scale. `rounds_eq` handles every public depth, including
  zero. `lincheck_eq` returns both reference claims and the verifier's equation
  test for arbitrary local evaluations. `repetition_eq` combines four phase
  laws. `plain_eq` uses the repetition law twice.

These are equations on encoded inputs. They do not establish independence of
challenges, knowledge soundness, privacy or equivalence to deployed Flock.
The existing verifier and its security results remain separate.

## Execution checks

From `experimental/` with Lean 4.34.0, run

```sh
bash check.sh --flock-plain
bash check.sh --flock-plain-run
```

The first checks and audits the proofs. The second also runs the
[examples](../../../evidence/Constructions/Flock/Plain/). A small Boolean
session connects the projected peers, checks all nine cuts of eight deliveries
and corrupts the second answer. The F128 tests use sample constraints and
weights, compare both claims and the verdict, and check every planned bit at
64, 128 and 256 entries. They evaluate the graph and its delivery plan.

[Delivery.lean](../../../evidence/Proofs/Flock/Plain/Delivery.lean) caches
intermediate results when reading that plan. `traffic_eq` proves equality to
Core's plan. Given successful projection, `complete` and `delivered_prefix`
relate the plan to the endpoints in sender order, including a refused delivery.
The cache belongs in Core if adopted for other programs. Keep one definition
of the delivery order there.
