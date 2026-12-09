module

public import Properties.Spec.Sound
public import CoreOnsite

/-!
# Network attestation's spec is sound for network attestation's run

`Communication.spec` is network attestation's run over one monitoring period by its own rounds
(`NetworkVerifier.RunSpec.spec`), as on site's list holds it (`Core.Onsite.communication`). `Communication.RunHeld`: the
verifier holds a message at each of its places of the order (`VerifierAt`): the attester's starts at `START_AT`, for
each epoch `i` below the parameters' `windows` the output record, the three certificates and the registrations at
their places from `epochAt i`, the prover's commitment at `commitmentAt` and its evidence at `evidenceAt`; and the case
the last round reads off those messages (`NetworkVerifier.RunSpec.case` at `heldOf`) decodes, under the period check's
own decoders, to parameters, a commitment and evidence at which `NetworkVerifier.Period.check` accepts with a public and
a profile, the acceptance `Properties.NetworkPeriod`'s statements take. `Communication.Holds`: the spec is sound at 0
for `RunHeld` of its run up to its bit, at every parameters, statement, device family and fuel.
`Communication.OnsiteHolds`: so is on site's spec, which says the list's statement first, for network attestation's run
inside the list's run inside it, at the parameters its entry takes from that statement.
Each holds on every device, so it says nothing of who signed, of time on a real clock, or that the traffic the attester
observed is the link's.
-/

@[expose] public section

namespace Properties.Onsite.Communication

open Core Core.Spec
open Lean (Json)
open NetworkVerifier

/-- **Network attestation's run as a spec.** -/
abbrev spec : Spec := RunSpec.spec

/-- The verifier's places of network attestation's order at `pp`: the attester's starts; for each epoch `i` below the
parameters' `windows`, its places from `OUT_RECORD_IN` on, the output record, the three certificates and the
registrations; the prover's commitment; and its evidence. -/
def VerifierAt (pp : RunSpec.Params) (k : Nat) : Prop :=
  k = RunSpec.START_AT ∨
    (∃ i < pp.checked.windows, ∃ j < RunSpec.EPOCH, RunSpec.OUT_RECORD_IN ≤ j ∧ k = RunSpec.epochAt i + j) ∨
    k = RunSpec.commitmentAt pp ∨ k = RunSpec.evidenceAt pp

instance decidableVerifierAt (pp : RunSpec.Params) (k : Nat) : Decidable (VerifierAt pp k) := by
  unfold VerifierAt
  infer_instance

/-- What the verifier holds of the log `L` at the places of network attestation's order at `pp`: the message at each
of its places (`VerifierAt`), nothing at the others. -/
def heldOf (pp : RunSpec.Params) (L : Log) : Held :=
  (Array.range (RunSpec.evidenceAt pp + 1)).map fun k =>
    if VerifierAt pp k then (L.message k).map fun e => ⟨e.bytes, e.time⟩ else none

/-- **What network attestation's run establishes**: the verifier holds a message of `run` at each of its places
(`VerifierAt`), and the case the last round reads off them (`RunSpec.case` at `heldOf`), the check's parameters, the
commitment and the evidence, decodes under the period check's decoders to `p`, `c` and `ev`, at which the period
check accepts with the public `pub` and the profile `prof`. -/
def RunHeld (pp : RunSpec.Params) (run : Run) : Prop :=
  (∀ k, VerifierAt pp k → ∃ e, (run.log.of .verifier).message k = some e) ∧
    ∃ params commitment evidence : ByteArray,
      RunSpec.case pp (heldOf pp (run.log.of .verifier)) = .ok (params, commitment, evidence) ∧
      ∃ p c ev pub prof, (canonicalJson params >>= NetworkVerifier.Period.paramsOf) = .ok p ∧
        NetworkVerifier.Period.commitmentOf commitment = .ok c ∧ NetworkVerifier.Period.evidenceOf evidence = .ok ev ∧
        NetworkVerifier.Period.check p c ev = .accept pub prof

/-- **Network attestation's spec is sound at 0** for `RunHeld` of its run up to its bit, on every device family and
for every fuel. -/
def Holds : Prop :=
  ∀ (pp : RunSpec.Params) (x : Json) (device : Party → Nat → Device) (fuel : Nat),
    spec.SoundFor pp x device fuel (fun run => RunHeld pp (resultOf run.log)) 0

/-- **What on site's run establishes of network attestation**: the verifier holds the statement `x` the prover said,
read at place 0, network attestation's parameters are `pp` with what they take from `x`
(`Core.Composition.Entry.paramsIn`), and `RunHeld` at them holds of what the run holds inside the list's run, at place
2, inside network attestation's, at place 0. -/
def OnsiteHeld (pp : Json) (run : Run) : Prop :=
  ∃ e, (run.log.of .verifier).message 0 = some e ∧ ∃ x, Composition.Statement.read e.bytes = .ok x ∧
    ∃ q, Core.Onsite.communication.paramsIn pp (x.stated Core.Onsite.communication.hosted.spec.id) = .ok q ∧
      RunHeld q { log := (run.log.inside 2).inside 0 }

/-- **On site's spec is sound at 0** for `OnsiteHeld` of its run, on every device family and for every fuel. -/
def OnsiteHolds : Prop :=
  ∀ (pp : Core.Onsite.list.spec.Params) (x : Core.Onsite.list.spec.Statement) (device : Party → Nat → Device)
    (fuel : Nat),
    Core.Onsite.list.spec.SoundFor pp x device fuel (fun run => OnsiteHeld pp.1 run) 0

end Properties.Onsite.Communication
