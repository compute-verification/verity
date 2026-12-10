module

public import Proofs.Properties.Onsite.Entries
public import Proofs.Properties.Onsite.Space
public import Proofs.Properties.Onsite.Adaptive
public import Proofs.Properties.Spec.AllWithFuel

/-!
# The list of on site's entries, and on site's spec, are sound for PoUS's run: the proofs

No other entry of on site's list uses an id PoUS's uses (`Properties.Onsite.communication_apart_space` and the four
beside it, with `space_apart_wiped`), so the list is sound for what PoUS's entry, as the list holds it, is sound for
(`spaceList`, by `Core.Spec.AllWith.allSoundWith`). PoUS's entry is sound at the parameters it takes (`listedHolds`,
by `Properties.Remote.listedSound` and `entryHolds`), so the list is sound for it (`listHolds`). On site's spec says the
statement first and has the attesters among its parties, so it is sound for the same of the list's run at place 2
(`onsiteHolds`, by `Properties.Onsite.onsiteSound`).
-/

@[expose] public section

namespace Properties.Onsite.Space

open Core Core.Spec
open Lean (Json)

/-- **PoUS's entry, as on site's list holds it, is sound at 0** for `RunHeld` of its run up to its bit at the
parameters it takes from the statement, on every device family and for every fuel. -/
theorem listedHolds (pp : Json) (x : Composition.Stated) (device : Party → Nat → Capabilities) (fuel : Nat) :
    Core.Onsite.space.listed.spec.SoundFor pp x device fuel
      (fun run => ∃ q, Core.Onsite.space.paramsIn pp x = .ok q ∧ RunHeld q (resultOf run.log)) 0 :=
  Properties.Remote.listedSound Core.Onsite.space (fun q _ R => RunHeld q R) (fun q x => entryHolds q x) pp x device
    fuel

/-- **The list of on site's entries is sound at 0** for `RunHeld` of PoUS's run inside it, at place 2, up to its bit,
at the parameters PoUS's entry takes from its statement, on every device family and for every fuel. -/
def ListHolds : Prop :=
  ∀ (pp : (Spec.all specs).Params) (x : (Spec.all specs).Statement) (device : Party → Nat → Capabilities)
    (fuel : Nat),
    (Spec.all specs).SoundFor pp x device fuel
      (fun run => ∃ q, Core.Onsite.space.paramsIn pp.2.2.1 x.2.2.1 = .ok q ∧
        RunHeld q (resultOf (run.log.inside 2))) 0

/-- **The list of on site's entries is sound at 0 for `G` of PoUS's run inside it**, at place 2, at the parameters
PoUS's entry takes from its statement, where that entry, as on site's list holds it, is sound at 0 for `G` of its
run. -/
theorem spaceList (G : Core.Onsite.space.hosted.spec.Params → Composition.Stated → Run → Prop)
    (hG : ∀ pp x device fuel, Core.Onsite.space.listed.spec.SoundFor pp x device fuel
      (fun run => ∃ q, Core.Onsite.space.paramsIn pp x = .ok q ∧ G q x (resultOf run.log)) 0)
    (pp : (Spec.all specs).Params) (x : (Spec.all specs).Statement) (device : Party → Nat → Capabilities) (fuel : Nat) :
    (Spec.all specs).SoundFor pp x device fuel
      (fun run => ∃ q, Core.Onsite.space.paramsIn pp.2.2.1 x.2.2.1 = .ok q ∧
        G q x.2.2.1 (resultOf (run.log.inside 2))) 0 := by
  obtain ⟨p0, p1, p2, p3, p4, p5, p6, ⟨⟩⟩ := pp
  obtain ⟨x0, x1, x2, x3, x4, x5, x6, ⟨⟩⟩ := x
  have h := AllWith.allSoundWith specs (p0, p1, p2, p3, p4, p5, p6, ()) (x0, x1, x2, x3, x4, x5, x6, ()) 2
    (fun R => ∃ q, Core.Onsite.space.paramsIn p2 x2 = .ok q ∧ G q x2 R) 0
  exact h.2.2.1 rfl (by decide) (hG p2 x2)
    ⟨fun _ _ hi hp => communication_apart_space hi hp, fun _ _ hi hp => policy_apart_space hi hp,
      fun h => absurd rfl h, fun _ _ hi hp => work_apart_space hi hp,
      fun _ _ hi hp => bandwidth_apart_space hi hp, fun _ _ hi hp => sampled_apart_space hi hp,
      fun _ _ hi hp => space_apart_wiped hp hi, trivial⟩ device fuel

theorem listHolds : ListHolds := fun pp x device fuel =>
  spaceList (fun q _ R => RunHeld q R) listedHolds pp x device fuel

theorem runHeld_prefix {pp : PousVerifier.RunSpec.Params} {X Y : Log}
    (h : ∃ C, X.of .verifier ++ C = Y.of .verifier) (hX : RunHeld pp { log := X }) : RunHeld pp { log := Y } := by
  obtain ⟨s, e, hs, he, rest⟩ := hX
  exact ⟨s, e, Properties.Remote.message_prefix h hs, Properties.Remote.message_prefix h he, rest⟩

theorem onsiteHolds : OnsiteHolds := fun pp x device fuel =>
  onsiteSound 2
    (fun pp x R => ∃ q, Core.Onsite.space.paramsIn pp.2.2.1 (x.stated Core.Onsite.space.hosted.spec.id) = .ok q ∧
      RunHeld q R)
    (fun _ _ _ _ h ⟨q, hq, hR⟩ => ⟨q, hq, runHeld_prefix h hR⟩)
    (fun pp _ device fuel => listHolds pp _ device fuel) pp x device fuel

end Properties.Onsite.Space
