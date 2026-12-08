module

public import Properties.Spec.Sound
public import Properties.Remote

/-!
# The inference-only policy's spec is sound

`Policy.spec` is the policy's check as a spec (`Core.Protocol.checked`), as its entry in a list holds it
(`Core.Composition.Entry.ofCheck`): the prover sends the commitment, the evidence and the blobs, and the last round is
the policy's answer. `Policy.RunHeld`: what the verifier holds of a run at places 0 and 1, the commitment and the evidence,
decodes with the parameters under the policy's own decoders to a case that `Properties.Remote.PolicyHeld` holds of.
`Policy.Holds`: the spec is sound at 0 for `RunHeld` of its run up to its bit (`Core.Spec.resultOf`), at every parameters,
statement, device family and fuel. `Policy.EntryHolds`: so is the policy's entry in remote's list
(`Core.Composition.Entry.ofCheck`). `Policy.ListHolds`: so is the list of remote's three entries, for the policy's run
inside it, and `Policy.RemoteHolds`: so is remote's spec, which says the list's statement first.
-/

@[expose] public section

namespace Properties.Spec.Policy

open Core Core.Spec
open Lean (Json)

/-- **The inference-only policy's check as a spec**, as its entry in a list holds it. -/
abbrev spec : Spec :=
  Protocol.checked InferenceOnlyVerifier.Protocol.protocol.id
    (fun pp c _ e blobs => (InferenceOnlyVerifier.Protocol.protocol : BlobProtocol).answer pp c e blobs) true

/-- **What the policy's run establishes**: what the verifier holds of `run` at places 0 and 1 decodes, with the
parameters `pp`, under the policy's decoders, to `p`, `c` and `e`, and `PolicyHeld p c e`. -/
def RunHeld (pp : ByteArray) (run : Run) : Prop :=
  ∃ c e : Entry, (run.log.of .verifier).message 0 = some c ∧ (run.log.of .verifier).message 1 = some e ∧
    ∃ p cc ee, (canonicalJson pp >>= InferenceOnlyVerifier.Protocol.paramsOf) = .ok p ∧
      InferenceOnlyVerifier.Protocol.commitmentOf c.bytes = .ok cc ∧
      InferenceOnlyVerifier.Protocol.evidenceOf e.bytes = .ok ee ∧ Properties.Remote.PolicyHeld p cc ee

/-- **The policy's spec is sound at 0** for `RunHeld` of its run up to its bit, on every device family and for every
fuel. -/
def Holds : Prop :=
  ∀ (pp : ByteArray) (x : Json) (device : Party → Nat → Device) (fuel : Nat),
    spec.SoundFor pp x device fuel (fun run => RunHeld pp (resultOf run.log)) 0

/-- **The policy's entry in remote's list**, its spec on the statement the list gives it. -/
abbrev entry : Spec :=
  (Composition.Entry.ofCheck Remote.V1.tied Remote.V1.ties InferenceOnlyVerifier.Protocol.protocol).hosted.spec

/-- **The policy's entry is sound at 0** for `RunHeld` of its run up to its bit, on every device family and for every
fuel. -/
def EntryHolds : Prop :=
  ∀ (pp : ByteArray) (x : Composition.Stated) (device : Party → Nat → Device) (fuel : Nat),
    entry.SoundFor pp x device fuel (fun run => RunHeld pp (resultOf run.log)) 0

/-- Remote's three entries' specs: the policy's, Pearl+'s and SPOT's. -/
abbrev specs : List Spec := Hosteds.specs (Remote.V1.entries.map Composition.Entry.hosted)

/-- **The list of remote's entries is sound at 0** for `RunHeld` of the policy's run inside it, up to its bit, on
every device family and for every fuel. -/
def ListHolds : Prop :=
  ∀ (pp : (Spec.list specs).Params) (x : (Spec.list specs).Statement) (device : Party → Nat → Device) (fuel : Nat),
    (Spec.list specs).SoundFor pp x device fuel (fun run => RunHeld pp.1 (resultOf (run.log.inside 0))) 0

/-- Remote's spec: the prover says the statement, and then there is one run of the list of its entries on it. -/
abbrev remote : Spec := Remote.V1.list.spec

/-- **What remote's run establishes of the policy's**: `RunHeld` of what the run holds inside the list's run, at
place 1, inside the policy's, at place 0. -/
def RemoteHeld (pp : ByteArray) (run : Run) : Prop := RunHeld pp { log := (run.log.inside 1).inside 0 }

/-- **Remote's spec is sound at 0** for `RemoteHeld` of its run, on every device family and for every fuel. -/
def RemoteHolds : Prop :=
  ∀ (pp : remote.Params) (x : remote.Statement) (device : Party → Nat → Device) (fuel : Nat),
    remote.SoundFor pp x device fuel (fun run => RemoteHeld pp.1 run) 0

end Properties.Spec.Policy
