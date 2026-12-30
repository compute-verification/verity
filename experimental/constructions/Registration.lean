module

public import constructions.Registration.Protocol
public import constructions.Registration.Honest
public import constructions.Registration.Sound

/-! # The registration log check

The prover registers its hardware, its values and each day's circuit in a log: a sequence of entries,
each naming the digest of the one before. The verifier folds the whole log and tests a period's
declaration against it. The graph (`graph`) has two inputs and one turn, the verifier's test of both.

In Core's design. Computation: none: this is a log and the verifier's fold of it (`fold`). Construction: none:
the prover has no turn, and there is no y and no T. Response: the log itself. Handoff: not applicable:
`registeredAtSetup` supplies Core's `Security.RegisteredAtSetup`, given `reads`. Program form: plain Lean
functions called from the graph's rounds; none is in Core's Dataflow yet.

## (i) What the prover has to solve

Fixed before each challenge: there is no challenge, and the prover has no turn.
* Before the log: the verifier's `Scheme`, a Lean parameter no message carries: the hash, the entries'
  rules (`admit`, `complete`, which hold the auditor's figures) and what a declaration may cite (`cited`).
* The log and a period's declaration are the graph's two inputs, read in one turn, so the graph orders
  neither before the other. That the log is sent at setup, before the declaration, is a requirement on
  the caller. A digest orders the entries among themselves, not in time.

Still the prover's choice:
* The whole log and the declaration.

## (ii) What acceptance establishes

* `accepted`. ONE execution, any prover. No assumption. The log spells entries that fold to a head and
  a complete state, and the declaration cites only what that state registers. Error 0.
* `fold_concat`. ONE log, no assumption: it folds exactly when each entry names the head of those
  before it and its rule admits it after them.
* `head_binds`, the headline. ONE pair of logs that fold to one head. Break returned: the finder `findBreak`
  (`Common.HashCollision`) returns two different texts they hash with one digest. Otherwise they are one log. Error 0. It uses
  `Scheme`'s two laws: an entry's text determines it, and none is the genesis's.
* `registeredAtSetup_of_message`, `registeredAtSetup`. A family of runs. The first gives Core's
  `Security.RegisteredAtSetup` with the log's message as setup; the second with its head as setup,
  where the finder returns no break between runs that share a head (`clean`). No COUNT here:
  how often `findBreak` succeeds is bounded nowhere in this library; the deployed hash's is
  `Proofs.Constructions.Finder`'s `F.Pr H` (`pr_claims`). `Prop` still to be proved, for both: `reads`, that
  each run's registered gates hold their entries (Core's `Security.Registered`).

* `satisfiable`, `setup_satisfiable` (`Satisfiable.lean`): the hypotheses of `head_binds` and `registeredAtSetup` hold
  together.

Not established:
* That the registered hardware exists or is all there is, or that the auditor's figures are the
  hardware's.

## (iii) How Verity uses it

`agree` is Core's `Security.RegisteredAtSetup.agree` applied to `registeredAtSetup`. First missing
hypothesis: `reads`, which is also the policy check's `pinned`. Core also lacks a caller: its
`Rounds.period` hands each child the declaration alone, and this graph has two inputs.

The deployed check (`security/Proofs/Constructions/Registration/Refines.lean`):
* `refines_iff`. It accepts a log exactly when `folded` does at the deployed primitives (`deployed`),
  with the same state and head. It reads the log alone: `cited` has no deployed counterpart.
* No deployed list runs it today: only tests call its executable.

Parameter point: none. The check has no size and no error.

Do not conclude: that a registered value is the value a run used. That is `reads`. -/

@[expose] public section
