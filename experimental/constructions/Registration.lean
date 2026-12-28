import constructions.Registration.Protocol
import constructions.Registration.Honest
import constructions.Registration.Sound

/-! # The registration log check

The developer registers its hardware, its values and each day's circuit in a log, a sequence of
entries each of which names the digest of the one before. The verifier folds the whole log. No
deployed list runs the registration check today: only tests call its executable.

## (i) What is fixed before what

1. The verifier's `Scheme`: the hash, the entries' rules (`admit`, `complete`, which hold the
   auditor's figures) and what a declaration may cite (`cited`).
2. The log, the prover's choice, sent at setup: the graph's input 0. Its head is the digest of its
   last entry; `view` is its head and folded state.
3. A period's declaration, the prover's choice after the log: input 1.

The protocol is one graph of Core's, `graph : Graph I 2`: one turn of the verifier's, a test of
both inputs (`check`). There is no coin and the prover has no turn. The check sees one finished
log: a digest orders the entries among themselves, not in time.

## (ii) What acceptance establishes

Each line is about ONE execution or a family of them, with error 0.

* `accepted`: for any prover, an accepted run's log spells entries that fold to a head and a state
  (`fold`), the state is complete, and the declaration cites only what the state registers.
  Hypothesis: the verifier is not the prover. No assumption.
* `fold_concat`: a log folds exactly when each entry names the head of those before it and its
  rule admits it after them. No assumption.
* `head_binds`: two logs that fold to one head are one log, or an explicit break the theorem
  returns: two different texts they hash with one digest (`Collides`). It uses the two laws of
  `Scheme`: an entry's text determines it, and none is the genesis's.
* `registeredAtSetup_of_message`: Core's `Security.RegisteredAtSetup` with the log's message as
  setup. `registeredAtSetup`: the same with the head as setup, where the break of `head_binds` is
  absent between runs that share a head (`clean`). Both take `reads`, that each run's registered
  gates hold their entries: Core's `Registered`, a `Prop` still to be proved (the proof layer's).
* `Honest.lean`: accepted and rejected runs by evaluation.

Not established: that the registered hardware exists or is all there is, or that the auditor's
figures are the hardware's.

## (iii) How Verity uses it

`agree` is Core's `Security.RegisteredAtSetup.agree` applied to `registeredAtSetup`: two references
to one entry, in runs with one head, read one value. The policy's `core` takes the same `Registered`
as its `pinned`. The first missing hypothesis is `reads`. Core has no caller for the graph:
`Rounds.period` hands each child the declaration alone, so today the log would ride in it.

## The changes from the deployed check

Two. The declaration is a second input and `cited` compares it with the log: the deployed check
reads the log alone, and no deployed check makes the comparison. The entries' rules are the
parameters `admit` and `complete`; the refinement (`Proofs.Constructions.Registration.Refines`)
instantiates them with the deployed fold and the Site's completeness. -/
