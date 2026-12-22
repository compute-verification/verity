# Handoff: minimal Flock argument, VEIL and SPOT

Working record against `security/extraction/BRIEF.md`. Each claim is **proved**, **conditional** (on named
hypotheses) or **open**. Commits are immutable; branch heads move.

## Integrated branch

`claude/jolly-heisenberg-7ehrlw`. Core `3cb6307a64` is merged. From `experimental/` with Lean 4.34.0 on `PATH`:

```
bash check.sh --core && bash check.sh --rounds && bash check.sh --definitions && bash check.sh --security
bash check.sh --review && bash check.sh --accounting && bash check.sh --proofs
```

At `557d0d27` all seven pass; `--proofs` audits 2,323 theorem declarations from 195 modules and allows only
`propext`, `Quot.sound` and `Classical.choice`.

## The relation (lead step 1)

`experimental/security/Definitions/Protocols/Circuit.lean`, 68 lines, imports the circuit description and the
commitment type only.

| Claim | Where | Status |
|---|---|---|
| Statement = claimed gates and ordered `(port, commitment)` entries of one circuit under one commitment; witness = one trace and a blind per port; `Holds` = claimed gates follow their wires and every port opens | `CircuitStatement`, `Witness`, `Holds` | definition |
| A fully claimed witness's trace is the circuit evaluated on its inputs | `Holds.evaluates` | proved |
| Two witnesses that read the ports alike, with every input in a port, have one trace | `Holds.unique` | proved |
| Two witnesses of statements sharing an entry that read it differently are a collision, as data | `Holds.collision` | proved |
| A witness following a fixed reference gives SPOT's `LocallyCorrect` at the reference's values | `Holds.locally_correct` | proved |
| Honest witness; a changed output commitment has no witness; an unbound commitment has two witnesses that are its collision | `evidence/Examples/Circuit.lean` | proved |

Binding is never a hypothesis. `Collision` is a structure, because a hash commitment always has collisions.

## SPOT over the argument (lead step 5)

| Claim | Where | Status |
|---|---|---|
| For any references fixed before each challenge: budget met, or accepted samples ≤ `maxUndetected` + exceptional samples. Exceptional = accepted, and for a needed block no witness of the selected statement `⟨child j w.2, ports w j⟩` holds and follows the reference | `Verity.Compute.two_stage_argument` (`Proofs/Accounting/Compute/Argument.lean`) | proved |
| Some fixed reference has departures² ≤ ordered pairs of runs exhibiting different values | `Security.reference` (`Proofs/Protocols/Binding.lean`) | proved |
| Exceptional samples ≤ extraction failures + a binding term in collisions, with references chosen from the runs | branch `claude/spot-binding` | open, in progress |
| The executable SPOT round protocol runs with real Flock as its base argument | branch `claude/flock-executable` | open, in progress |

## Workers

| Branch | Owner of | Latest reported commit | State |
|---|---|---|---|
| `claude/shared-interaction` | interaction model: `Supply`, `Strategy`, `deviate`, `Experiment`, `Model`, `Measurement`; both of Core's regression cases as checks | `9ab785ec` | merged at `b0694b4a` |
| `claude/minimal-pouw` | `PoUW.Product.product_computed`: port delivery and input separation give `Matches` on computed gates | `0284d071` | merged at `fa2d0922` |
| `claude/minimal-pous` | `Accounting.Timed.timed_read`, conditional on `past`, `fresh`, `onTime`, `target` | `f672a4ce` | porting to the shared interaction |
| `claude/minimal-poub` | `PoUB.receipt_requires`, conditional on `accepted`, `emitted`, `measured`, `binds` | `4a41684e` | porting to the shared interaction |
| `claude/flock-executable` | real `Flock.verify` on the `plain-tree` fixture through Core rounds | in progress | |
| `claude/flock-proof-chain` | reduction to `CircuitStatement.Holds`; `KnowledgeSound` instance for one plain table | in progress (`4a97eb87`) | |
| `claude/veil-standalone` | standalone VEIL, masked repetition, SHVZK at every coin | in progress (`5d02dfb9`) | |
| `claude/spot-binding` | the binding term of two-stage SPOT | in progress | |

Recoverable work kept off the critical path: `claude/tabzk-fold-wip` at `493ae1e6`, `claude/veil-landing-wip` at
`8cd3fb30`.

## Open at the interaction layer (from its owner)

1. A deviating party cannot send at a round whose declared dependency is absent.
2. Nothing ties `Model.usage` to `Model.strategy`; each hardware model must supply it.
3. One party deviates at a time; coalitions are not modelled.
