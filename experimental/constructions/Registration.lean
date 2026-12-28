import constructions.Registration.Protocol
import constructions.Registration.Honest
import constructions.Registration.Sound

/-! # The registration log check

The developer registers its hardware, its values and each day's circuit in a log, a sequence of
entries each of which names the digest of the one before. The verifier folds the whole log. No
deployed list runs the registration check today: only tests call its executable.

## (i) What is fixed before what

1. The verifier's `Scheme`: the hash, the entries' rules (`admit` and `complete`, which hold the
   auditor's figures) and what a declaration may cite (`cited`).
2. The log, the prover's choice, sent at setup: the graph's input 0. Its head is the digest of its
   last entry, and `view` is its head and folded state.
3. A period's declaration, the prover's choice after the log: input 1.

The protocol is one graph of Core's, `graph : Graph I 2`: one turn of the verifier's, a test of
both inputs (`check`). There is no coin and the prover has no turn. The check sees one finished
log: a digest orders the entries among themselves, not in time.

## (ii) What acceptance establishes

Error 0 throughout. The first three lines are about ONE execution, the last about a family.

* `accepted`: for any prover, an accepted run's log spells entries that fold to a head and a
  complete state, and the declaration cites only what that state registers. No assumption.
* `fold_concat`: a log folds exactly when each entry names the head of those before it and its
  rule admits it after them. No assumption.
* `head_binds`: two logs that fold to one head are one log, or an explicit break the theorem
  returns: two different texts they hash with one digest (`Collides`). It uses `Scheme`'s two
  laws: an entry's text determines it, and none is the genesis's.
* `registeredAtSetup_of_message`: Core's `Security.RegisteredAtSetup` with the log's message as
  setup. `registeredAtSetup`: the same with the head as setup, where that break is absent between
  runs that share a head. Both take `reads`, that each run's registered gates hold their entries:
  Core's `Registered`, a `Prop` still to be proved (the proof layer's).

Not established: that the registered hardware exists or is all there is, or that the auditor's
figures are the hardware's.

## (iii) How Verity uses it

`agree` is Core's `Security.RegisteredAtSetup.agree` applied to `registeredAtSetup`. The first
missing hypothesis is `reads`, which is also the policy's `pinned`. The first missing piece on
Core's side: `Rounds.period` hands each child the declaration alone, so nothing calls a graph of
two inputs yet.

Two changes from the deployed check, which reads the log alone: the declaration is a second input
that `cited` compares with the log, and the entries' rules are the parameters `admit` and
`complete` (`Proofs.Constructions.Registration.Refines` instantiates them). -/
