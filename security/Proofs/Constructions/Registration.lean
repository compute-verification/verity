import Proofs.Constructions.Registration.Relation
import Proofs.Constructions.Registration.Verifier
import Proofs.Constructions.Registration.Sound
import Proofs.Constructions.Registration.Complete
import Proofs.Constructions.Registration.Setup
import Proofs.Constructions.Registration.Encode

/-!
# Registration: the check of a registration log (`Core.Registration.check`)

The developer registers its hardware, its values θ, a compiler and each day's circuit in a log, a sequence of entries
each of which names the digest of the one before. The check (`accepted`) reads the whole log and the auditor's figures.
No configuration runs it: neither list has it, and only tests call its executable `core-registration`.

## (i) What is fixed before what

1. The auditor's figures and keys (`Auditor`) and which of the two composites is checked, remote or onsite.
2. The log, all of it the developer's choice: site, information and declaration entries. Its head is the digest of the
   last.

Nothing is drawn. The check sees one finished log, so it does not show that one entry was made before any other event, a
challenge included: a digest orders the entries among themselves, not in time.

## (ii) What acceptance establishes

Every line has error 0 and none is a probability. The first four are about ONE execution, the rest about two or more.

* `sound`: the log, read in the model (`denote`), satisfies `Holds`: every entry is valid after those before it, and the
  registered site is complete against the auditor's figures. The view a protocol reads is the model's. No assumption.
* `facts`: a valid log's view holds `Facts` (devices known to the auditor within its tolerance, boundary links covered,
  each value and each day registered once), and its entries are chained. No assumption.
* `complete`: a log that satisfies `Holds` and registers no configuration item (`Modelled`) is accepted. No assumption,
  under digests that name the log's things (`Names`), which every accepted log has (`names_of_ran`).
* `roots_logged`: every gate Policy takes as registered lies under a root of the accepted log. Hypothesis:
  `DocketLogged`, that the docket's first record registers only what the log does, a `Prop` still to be proved.
* `head_binds`: two accepted logs with one head are the same log, or an explicit break, two different strings they hash
  with one SHA-512 digest. No other assumption (`encodes`: an entry's text determines it).
* `registeredAtSetup`: runs whose logs share a head read one table of registered values. Hypotheses: `clean`, that the
  explicit break of `head_binds` is absent among them; and `reads`, that each run's registered gates hold their entries,
  a `Prop` still to be proved. `registeredAtSetup_of_message` needs no `clean`, for runs whose message holds the whole
  log.

No idealized primitive, trusted device or restriction on the adversary's computation is used.

What acceptance does not establish: that the registered hardware exists or is all there is; that the auditor's figures
are the hardware's; that a builder's compiler has the registered cap (`Properties.Registration.Caps`); or that the
values Policy reads are the log's (`DocketLogged`).

## (iii) How Verity uses it

`Setup.lean` proves Core's premise `Security.RegisteredAtSetup` for accepted logs. `Security.RegisteredAtSetup.agree`
then gives that two references to one entry, in any two runs with that setup, read one value. The first missing
hypothesis is `reads`; Policy's `registered_of_opened` is the step that would give it, from openings. For the run Policy
checks, `DocketLogged` is missing too: Policy reads its values from a docket, which the deployed lists take from the
prover's statement (`Core.Remote.policyTakes`), and no deployed check compares that docket with a log.

The check is not yet a graph. It needs one of Core's with two inputs, `Graph I 2`:
* Input 0 is the whole log, sent by the developer at setup. Input 1 is a period's declaration, sent after it. Both come
  before the first challenge of any child. The head alone is not enough: the check folds the entries.
* One turn of the verifier's, a `test` on both. It decodes the log and asks `accepted`; decodes the declaration as
  Policy's case and asks its check; and, for each value `V` under root `R` that the docket's first record registers,
  looks in the log's view for a θ entry with that `V` and `R`. That comparison is `DocketLogged`, which has no
  executable form yet.
* `Rounds.policyCheck` lacks the first input: its test reads the declaration alone, and `Rounds.period` hands each child
  only that one message. Without changing Core, the declaration can carry the log and `policyCheck`'s test can do all of
  this. Setup is then the log read out of the declaration, and `registeredAtSetup_of` takes it so.

## Findings

* The deployed `RegistrationSound` is false (`not_registrationSound`): it asks that every onsite boundary link be
  certified, and a valid log may instead state why no certifier splits a link. `holds_iff_facts`: that is the only
  difference between the deployed `View.Holds` and `Facts`.

Files: `Relation` (`Holds`, `Facts`), `Verifier` (`accepted`, `denote`), `Sound`, `Complete`, `Encode` (`encodes`,
`head_binds`), `Setup`.
-/
