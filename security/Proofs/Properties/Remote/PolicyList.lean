module

public import Proofs.Properties.Remote.Entries
public import Proofs.Properties.Spec.ListWithFuel

/-!
# The list of remote's entries is sound for the policy's run: the proofs

The policy's entry uses its own id alone (`Properties.Remote.uses_policy`), and Pearl+'s and SPOT's none of it
(`Properties.Remote.uses_work`, `Properties.Remote.uses_sampled`). The policy's entry is sound at the parameters it
takes (`listedHolds`, by `Properties.Remote.listedSound` and `entryHolds`), and among the prover's, so the list is sound
for it (`Core.Spec.ListWith.listSoundWith`).
-/

@[expose] public section

namespace Properties.Remote.Policy

open Core Core.Spec
open Lean (Json)

/-- **The policy's entry, as remote's list holds it, is sound at 0** for `RunHeld` of its run up to its bit at the
parameters it takes from the statement, on every device family and for every fuel. -/
theorem listedHolds (pp : Json) (x : Composition.Stated) (device : Party → Nat → Device) (fuel : Nat) :
    policy.listed.spec.SoundFor pp x device fuel
      (fun run => ∃ q, policy.paramsIn pp x = .ok q ∧ RunHeld q (resultOf run.log)) 0 :=
  listedSound policy (fun q _ R => RunHeld q R) (fun q x => entryHolds q x) pp x device fuel

/-- **The list of remote's entries is sound at 0** for `RunHeld` of the policy's run inside it, up to its bit, at the
parameters the policy's entry takes from its statement, on every device family and for every fuel. -/
def ListHolds : Prop :=
  ∀ (pp : (Spec.list specs).Params) (x : (Spec.list specs).Statement) (device : Party → Nat → Device) (fuel : Nat),
    (Spec.list specs).SoundFor pp x device fuel
      (fun run => ∃ q, policy.paramsIn pp.1 x.1 = .ok q ∧ RunHeld q (resultOf (run.log.inside 0))) 0

theorem listHolds : ListHolds := by
  intro ⟨p0, p1, p2, ⟨⟩⟩ ⟨x0, x1, x2, ⟨⟩⟩ device fuel
  have h := ListWith.listSoundWith specs (p0, p1, p2, ()) (x0, x1, x2, ()) 0
    (fun R => ∃ q, policy.paramsIn p0 x0 = .ok q ∧ RunHeld q R) 0
  refine h.1 rfl (by decide) (fun device fuel => listedHolds p0 x0 device fuel)
    ⟨fun h => absurd rfl h, ?_, ?_, trivial⟩ device fuel
  · intro _ i hi hp
    rw [uses_policy hp] at hi
    rcases uses_work hi with h | h | h <;> exact absurd h (by decide)
  · intro _ i hi hp
    rw [uses_policy hp] at hi
    exact absurd (uses_sampled hi) (by decide)

end Properties.Remote.Policy
