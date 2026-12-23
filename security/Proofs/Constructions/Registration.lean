import Proofs.Constructions.Registration.Relation
import Proofs.Constructions.Registration.Verifier
import Proofs.Constructions.Registration.Sound
import Proofs.Constructions.Registration.Complete
import Proofs.Constructions.Registration.Adapter
import Proofs.Constructions.Registration.Encode

/-!
# Registration: the deployed check of a registration log (`Core.Registration.check`)

## Reader's map

The check against the model's relation (`Verity.Registration.Valid`, `Complete`) and Core's
(`Security.RegisteredAtSetup`). Every error is 0.

* `Relation.lean`: `Holds`, the relation, and `Facts`, what theorems read of a valid log (`facts`). `holds_iff_facts` is
  how `Facts` differs from the deployed `View.Holds`: only on onsite boundary links that state they are unmediated.
* `Verifier.lean`: `accepted`, the deployed check, and `denote`, the model's log of a deployed one.
* `Sound.lean`, `Complete.lean`: the theorems below.
* `Adapter.lean`: the only file that reads Core: `registeredAtSetup_of` and its two instances, and `sound_of_run`.
* `Encode.lean`: the format. An entry's canonical JSON determines the entry (`encodes`), and so a head names one log.

Headlines:

* `sound`: an accepted log's denotation satisfies `Holds`, and the view a protocol reads is the model's.
* `complete`: a log that satisfies `Holds` and registers no configuration item is accepted.
* `facts`: a valid log's view holds `Facts`, and the log is chained. The deployed `RegistrationSound` asks `View.Holds`
  in place of `Facts`, and is false: `not_registrationSound` is a valid onsite log of one host whose uplink states it is
  unmediated.
* `head_binds`: two accepted logs with one head are one, or a string one of them hashes collides with one of the other's.
* `registeredAtSetup`: Core's `RegisteredAtSetup` for runs that share a log's head. `Security.RegisteredAtSetup.agree`
  then gives that two references to one entry read one value. `registeredAtSetup_of_message`: the same for runs whose
  message carries the whole log, without `HeadBinds`.
* `sound_of_run`: an accepted run of Core's period with this check as a child holds a log that satisfies the relation.

The auditor's figures and keys are public inputs. A builder's compiler is the one its digest names (`compiler`), and
that this compiler has the registered cap (`Properties.Registration.Caps`) is not checked and not used here.

Imported from the deployed tree: the check, the model (`Definitions.Core.Site`, `Definitions.Registration.View`),
the site entry's refinement (`Properties.Site.entryValid`, `complete_iff`) and the facts of valid logs
(`Proofs.Core.Site`).

## Assumptions

| Name | Taken by | Status |
|---|---|---|
| `HeadBinds`: one head names one log, or two hashed strings collide | `registeredAtSetup` | proved (`head_binds`) |
| `clean`: no two of the runs that share a head have logs that collide under SHA-512 (`Collides`) | `registeredAtSetup` | conditional |
| `reads`: a run's registered gates hold their entries | both `registeredAtSetup` | conditional; Policy's `registered_of_opened` for the values |
| `Names`: the model's digests name the log's things | `complete` | proved for every accepted log (`names_of_ran`) |
| `DocketLogged`: Policy's docket registers what the log does | `roots_logged` | open: no deployed check compares them |

## For Core

* **No configuration runs this check**: neither remote's list nor onsite's has it, and only tests call its executable.
* **The check `DocketLogged` needs.** Policy's docket is its own parameter `log` followed by its commitment, the run's
  record. The deployed list fills that parameter from its statement (`Core.Remote.policyTakes`), and no list runs the
  registration check, so nothing ties it to a log `accepted` took. In Core's period the place is the policy's verdict
  (`Rounds.policyCheck`), which reads the declaration alone. That verdict would also have to depend on the round that carries
  the accepted log, sent before the first challenge, and check, for each entry of the docket's first record, that the log's
  view holds a θ entry with its value and root. `DocketLogged` is what that comparison decides, and `roots_logged` what it
  buys.
-/
