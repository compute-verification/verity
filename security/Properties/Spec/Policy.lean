module

public import Properties.Spec.Sound
public import Properties.Remote

/-!
# The inference-only policy's spec is sound

`Policy.spec` is the policy's check as a spec (`Core.Protocol.checked`), as its entry in a list holds it
(`Core.Composition.Entry.ofCheck`): the prover sends the commitment, the evidence and the blobs, and the last round is
the policy's answer. `Policy.RunHeld`: what the verifier holds of a run at places 0 and 1, the commitment and the evidence,
decodes with the parameters under the policy's own decoders to a case that `Properties.Remote.PolicyHeld` holds of.
`Policy.Sound`: the spec is sound at 0 for `RunHeld` of its run up to its bit (`Core.Spec.resultOf`), at every parameters,
statement, device family and fuel.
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
def Sound : Prop :=
  ∀ (pp : ByteArray) (x : Json) (device : Party → Nat → Device) (fuel : Nat),
    spec.SoundFor pp x device fuel (fun run => RunHeld pp (resultOf run.log)) 0

end Properties.Spec.Policy
