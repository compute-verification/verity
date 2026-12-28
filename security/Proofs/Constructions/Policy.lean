import Proofs.Constructions.Policy.Relation
import Proofs.Constructions.Policy.Verifier
import Proofs.Constructions.Policy.Sound
import Proofs.Constructions.Policy.Complete
import Proofs.Constructions.Policy.Witness
import Proofs.Constructions.Policy.Graph

/-!
# Policy: the inference-only check (`verity/inference-only/v0`)

The developer declares a circuit and divides its gates into inference blocks. The check
(`InferenceOnlyVerifier.Protocol.check`, here `accepts`) accepts where each block has at most `gamma` gates and reads at
most `num / den` fresh bits a gate, a fresh bit being one from outside the block that is not registered. Remote's and
onsite's lists both run it.

## (i) What is fixed before what

1. The auditor's limits (`Limits`): `gamma` and `num / den`, which the check reads, and `width`, which only the analysis
   reads.
2. Everything else is the prover's, in one case: the docket of earlier registration records, the Program and its
   parameters (the lists take these three from the prover's statement), the run's own record, the division (`owner`),
   and the inputs it calls registered (`theta`) with the records that registered them (`provenance`).

In the graph (`declaredPolicy`, Core's `Rounds.policyCheck`) all of 2 is the one declaration, its input, and the
verifier takes the one turn. Nothing is drawn, so every line below has error 0.

## (ii) What acceptance establishes

Every line is about ONE execution; none is a probability.

* `play_accepted`: an accepted execution of the graph, against any strategy, read a declaration whose case the deployed
  check accepts at the verifier's own limits, so `declared` and `sound` hold of it. No assumption but `sound`'s two.
* `declared`: the case declares a registered circuit `d` (`Declares`): the Program lays out its gates and wires, `theta`
  names its registered gates and `owner` its blocks. No assumption.
* `sound`: every such `d` satisfies the relation `Statement.Holds`, which is Core's `Security.Within`: a block has at
  most `gamma * width` operations, and reads at most `num * gamma / den` bits that are neither its own nor registered
  inputs. `policy_true` is the same as Core's executable policy. Two hypotheses. `Limits.FixedIn`: the case carries the
  auditor's limits; no assumption where the verifier supplies them. The gates of `d` have at most `width` bits: a `Prop`
  still to be proved for each circuit, decidable, which the check does not test.
* `roots`: every gate taken as registered lies under a root that the docket's first record registers. No assumption.
* `accepts_iff`: on a case in the check's form (`Formed`, decidable), it accepts exactly when the division meets the
  limits (`Complies`); `complete` is the honest half. No assumption but `FixedIn`.
* `core`: besides `sound`, each registered input a block reads holds the value registered at setup. Hypotheses:
  `sound`'s; `Opened`, that setup's and the run's values open the registered roots, a `Prop` still to be proved (it is
  the proof layer's); and `StringCommitment.Binds`, which `Hash.SecurityProofs.rowTree_binds` proves of the deployed
  trees up to an explicit break, a collision, which `Opened` takes to be absent.
* `satisfiable`: an accepted case at which every hypothesis of `sound` holds, with a Program of one gate.

No idealized primitive, trusted device or restriction on the adversary's computation is used.

What acceptance does not establish: that the machine computed the declared circuit (that is SPOT's and the
accounting's); what the operations of `d` are, since the check reads gates, widths and wires alone (`LaysOut`); or that
the docket is a validated registration log (`Registration.DocketLogged`, still to be proved).

## (iii) How Verity uses it

`core` applies Core's `Security.policy`: its hypothesis `ok` is `policy_true`, and its hypothesis `pinned` is
`registered_of_opened`. The first missing hypothesis is `Opened`: no theorem here gets it from an accepted proof. In
Core's `Rounds.period` the verifier runs `policyCheck` on the period's declaration, beside the proof and the accounting;
no theorem yet instantiates it with this test.

## Findings

* At limits read off the division itself every division of every circuit complies (`vacuous`), so accept says nothing
  unless the auditor fixed the limits before the run.
* The deployed `gamma` counts word-level gates and the relation counts bit operations, hence the factor `width`. The
  fresh input is in bits in both.

Files: `Relation`, `Verifier` (`accepts`, `describe`, `statement`), `Sound`, `Complete`, `Witness` (`satisfiable`),
`DecodeOne` (its Program, decoded in the kernel), `Graph` (the graph, and an accepted and a rejected run by evaluation).
-/
