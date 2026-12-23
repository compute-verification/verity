import Proofs.Constructions.Policy.Relation
import Proofs.Constructions.Policy.Verifier
import Proofs.Constructions.Policy.Sound
import Proofs.Constructions.Policy.Complete
import Proofs.Constructions.Policy.Adapter
import Proofs.Constructions.Policy.Witness

/-!
# Policy: the deployed inference-only check (`verity/inference-only/v0`) against Core's policy

## Reader's map

The check flips no coin, and every error is 0.

* `Relation.lean`: `Statement.Holds`, and its executable form (`holds_iff`). The relation is Core's own definition,
  `Security.Within`, and `Verifier.lean` states it of a circuit in Core's gate language, so these two files import Core's
  definitions; only `Adapter.lean` reads Core's rounds.
* `Verifier.lean`: `accepts`, the deployed check; `describe`, a one-bit circuit in Core's gate language, which computes
  what the circuit does (`evaluate_describe`); and `statement`, the statement of a registered circuit, bit by bit.
* `Sound.lean`, `Complete.lean`, `Adapter.lean`: the theorems below.
* `Witness.lean`: `satisfiable`, on the Program that `DecodeOne.lean` decodes in the kernel.

Headlines, for a case the check accepts and a registered circuit `d` it declares (`declared`: there is one):

* `sound`: `d` satisfies the relation at its declared division, with at most `gamma * width` operations and
  `num * gamma / den` fresh bits a block.
* `policy_true`: Core's executable policy holds of it, the hypothesis `ok` of `Security.policy`.
* `core`: the conclusion of Core's `Security.policy`, each free source holding setup's registered value.
* `roots`: every gate taken as registered lies under a root the docket's first record registers.
* `accepts_iff`: on a case in the check's form, accept is exactly `Complies`. `complete` is the honest half.
* `satisfiable`: an accepted case at which every premise of `sound` holds, on a Program of one gate.
* `sound_of_run`: an accepted run of Core's period read a declaration that satisfies the relation.

Not claimed: that the actual computation is the declared circuit, which is SPOT's and the accounting's; and the operations of
`d`, which this check, reading gates, widths and wires alone, does not fix (`LaysOut`).

Imported from the deployed tree: the check and its theorems (`ProtocolAccepts`, `DescAgrees`, `DescReports`, `Decodes`,
`ThetaProvenance`), the bit-level expansion (`ExpandSize`) and the commitments (`Hash.StringCommitment`).

## Assumptions

| Name | Taken by | Status |
|---|---|---|
| `Limits.FixedIn`: `gamma`, `num / den` are the auditor's, fixed before the run | `sound`, `complete` | conditional; without it accept says nothing (`vacuous`) |
| `wide`: every gate of `d` is at most `width` bits | `sound` | conditional, `Decidable`; `width` is the auditor's too |
| `Declares`: the Program lays out `d`, with the declared θ and division | all | proved to have an instance (`declared`) |
| `Opened`: setup's and the run's values open the registered roots, with no collision | `core` | conditional on the proof layer |
| `S.Binds H`: the root commitment binds | `core` | proved for the deployed trees up to a named collision (`Hash.SecurityProofs.rowTree_binds`) |
| `Formed`: the record names the Program and the check gives a verdict | `complete` | conditional, `Decidable` |

## For Core

* Nothing ties the docket to a validated registration log (`Registration.DocketLogged`, open).
-/
