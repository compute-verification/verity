module

public import Proofs.Properties.Onsite.Entries
public import Proofs.Properties.Onsite.Wipe
public import Proofs.Properties.Spec.ListWithFuel

/-!
# The list of on site's entries is sound for the wipe's run: the proofs

No other entry of on site's list uses an id the wipe's uses (`Properties.Onsite.communication_apart_wiped` and the five
beside it). The wipe's entry is sound at the parameters it takes (`listedHolds`, by `Properties.Remote.listedSound`
and `entryHolds`), and among the prover's, so the list is sound for it (`Core.Spec.ListWith.listSoundWith`).
-/

@[expose] public section

namespace Properties.Onsite.Wipe

open Core Core.Spec
open Lean (Json)

/-- **The wipe's entry, as on site's list holds it, is sound at 0** for `RunHeld` of its run up to its bit at the
parameters it takes from the statement, on every device family and for every fuel. -/
theorem listedHolds (pp : Json) (x : Composition.Stated) (device : Party → Nat → Device) (fuel : Nat) :
    Core.Onsite.wiped.listed.spec.SoundFor pp x device fuel
      (fun run => ∃ q, Core.Onsite.wiped.paramsIn pp x = .ok q ∧ RunHeld q (resultOf run.log)) 0 :=
  Properties.Remote.listedSound Core.Onsite.wiped (fun q _ R => RunHeld q R) (fun q x => entryHolds q x) pp x device
    fuel

/-- On site's seven entries' specs, as its list holds them. -/
abbrev specs : List Spec := Hosteds.specs (Core.Onsite.entries.map Composition.Entry.listed)

/-- **The list of on site's entries is sound at 0** for `RunHeld` of the wipe's run inside it, at place 6, up to its
bit, at the parameters the wipe's entry takes from its statement, on every device family and for every fuel. -/
def ListHolds : Prop :=
  ∀ (pp : (Spec.list specs).Params) (x : (Spec.list specs).Statement) (device : Party → Nat → Device)
    (fuel : Nat),
    (Spec.list specs).SoundFor pp x device fuel
      (fun run => ∃ q, Core.Onsite.wiped.paramsIn pp.2.2.2.2.2.2.1 x.2.2.2.2.2.2.1 = .ok q ∧
        RunHeld q (resultOf (run.log.inside 6))) 0

theorem listHolds : ListHolds := by
  intro ⟨p0, p1, p2, p3, p4, p5, p6, ⟨⟩⟩ ⟨x0, x1, x2, x3, x4, x5, x6, ⟨⟩⟩ device fuel
  have h := ListWith.listSoundWith specs (p0, p1, p2, p3, p4, p5, p6, ()) (x0, x1, x2, x3, x4, x5, x6, ()) 6
    (fun R => ∃ q, Core.Onsite.wiped.paramsIn p6 x6 = .ok q ∧ RunHeld q R) 0
  exact h.2.2.2.2.2.2.1 rfl (by decide) (fun device fuel => listedHolds p6 x6 device fuel)
    ⟨fun _ _ hi hp => communication_apart_wiped hi hp, fun _ _ hi hp => policy_apart_wiped hi hp,
      fun _ _ hi hp => space_apart_wiped hi hp, fun _ _ hi hp => work_apart_wiped hi hp,
      fun _ _ hi hp => bandwidth_apart_wiped hi hp, fun _ _ hi hp => sampled_apart_wiped hi hp,
      fun h => absurd rfl h, trivial⟩ device fuel

end Properties.Onsite.Wipe
