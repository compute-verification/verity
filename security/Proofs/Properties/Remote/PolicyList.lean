module

public import Proofs.Properties.Remote.Entries
public import Proofs.Properties.Spec.AllWithFuel

/-!
# The list of remote's entries is sound for the policy's run: the proofs

The policy's entry uses no id that Pearl+'s or SPOT's uses (`Properties.Remote.policy_apart_work`,
`Properties.Remote.policy_apart_sampled`). The policy's entry is sound at the parameters it
takes, in any list (`listedHoldsOf`, by `Properties.Remote.listedSound` and `entryHoldsOf`) and in remote's
(`listedHolds`), and among the prover's, so the list is sound for it (`Core.Spec.AllWith.allSoundWith`).
-/

@[expose] public section

namespace Properties.Remote.Policy

open Core Core.Spec
open Lean (Json)

/-- **The policy's entry, as a list whose subprotocols `same` commit to one record and which `ties` tie holds it, is
sound at 0** for `RunHeld` of its run up to its bit at the parameters it takes from the statement, on every device
family and for every fuel. -/
theorem listedHoldsOf (same : List String) (ties : List Composition.Tie) (pp : Json) (x : Composition.Stated)
    (device : Party → Nat → Capabilities) (fuel : Nat) :
    (Remote.V1.policyOf same ties).listed.spec.SoundFor pp x device fuel
      (fun run => ∃ q, (Remote.V1.policyOf same ties).paramsIn pp x = .ok q ∧ RunHeld q (resultOf run.log)) 0 :=
  listedSound (Remote.V1.policyOf same ties) (fun q _ R => RunHeld q R) (fun q x => entryHoldsOf same ties q x) pp x
    device fuel

/-- **The policy's entry, as remote's list holds it, is sound at 0** for `RunHeld` of its run up to its bit at the
parameters it takes from the statement, on every device family and for every fuel. -/
theorem listedHolds (pp : Json) (x : Composition.Stated) (device : Party → Nat → Capabilities) (fuel : Nat) :
    policy.listed.spec.SoundFor pp x device fuel
      (fun run => ∃ q, policy.paramsIn pp x = .ok q ∧ RunHeld q (resultOf run.log)) 0 :=
  listedHoldsOf Remote.V1.tied Remote.V1.ties pp x device fuel

/-- **The list of remote's entries is sound at 0** for `RunHeld` of the policy's run inside it, up to its bit, at the
parameters the policy's entry takes from its statement, on every device family and for every fuel. -/
def ListHolds : Prop :=
  ∀ (pp : (Spec.all specs).Params) (x : (Spec.all specs).Statement) (device : Party → Nat → Capabilities) (fuel : Nat),
    (Spec.all specs).SoundFor pp x device fuel
      (fun run => ∃ q, policy.paramsIn pp.1 x.1 = .ok q ∧ RunHeld q (resultOf (run.log.inside 0))) 0

theorem listHolds : ListHolds := by
  intro ⟨p0, p1, p2, ⟨⟩⟩ ⟨x0, x1, x2, ⟨⟩⟩ device fuel
  have h := AllWith.allSoundWith specs (p0, p1, p2, ()) (x0, x1, x2, ()) 0
    (fun R => ∃ q, policy.paramsIn p0 x0 = .ok q ∧ RunHeld q R) 0
  exact h.1 rfl (by decide) (fun device fuel => listedHolds p0 x0 device fuel)
    ⟨fun h => absurd rfl h, fun _ _ hi hp => policy_apart_work hp hi,
      fun _ _ hi hp => policy_apart_sampled hp hi, trivial⟩ device fuel

end Properties.Remote.Policy
