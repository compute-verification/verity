module

public import Proofs.Properties.Onsite.Entries
public import Proofs.Properties.Onsite.Wipe
public import Proofs.Properties.Onsite.Adaptive
public import Proofs.Properties.Spec.AllWithFuel

/-!
# The list of on site's entries, and on site's spec, are sound for the wipe's run: the proofs

No other entry of on site's list uses an id the wipe's uses (`Properties.Onsite.communication_apart_wiped` and the five
beside it). The wipe's entry is sound at the parameters it takes (`listedHolds`, by `Properties.Remote.listedSound`
and `entryHolds`), and among the prover's, so the list is sound for it (`Core.Spec.AllWith.allSoundWith`). On site's spec says the
statement first and has the attesters among its parties, so it is sound for the same of the list's run at place 2
(`onsiteHolds`, by `Properties.Onsite.onsiteSound`).
-/

@[expose] public section

namespace Properties.Onsite.Wipe

open Core Core.Spec
open Lean (Json)

/-- **The wipe's entry, as on site's list holds it, is sound at 0** for `RunHeld` of its run up to its bit at the
parameters it takes from the statement, on every device family and for every fuel. -/
theorem listedHolds (pp : Json) (x : Composition.Stated) (device : Party → Nat → Capabilities) (fuel : Nat) :
    Core.Onsite.wiped.listed.spec.SoundFor pp x device fuel
      (fun run => ∃ q, Core.Onsite.wiped.paramsIn pp x = .ok q ∧ RunHeld q (resultOf run.log)) 0 :=
  Properties.Remote.listedSound Core.Onsite.wiped (fun q _ R => RunHeld q R) (fun q x => entryHolds q x) pp x device
    fuel

/-- **The list of on site's entries is sound at 0** for `RunHeld` of the wipe's run inside it, at place 6, up to its
bit, at the parameters the wipe's entry takes from its statement, on every device family and for every fuel. -/
def ListHolds : Prop :=
  ∀ (pp : (Spec.all specs).Params) (x : (Spec.all specs).Statement) (device : Party → Nat → Capabilities)
    (fuel : Nat),
    (Spec.all specs).SoundFor pp x device fuel
      (fun run => ∃ q, Core.Onsite.wiped.paramsIn pp.2.2.2.2.2.2.1 x.2.2.2.2.2.2.1 = .ok q ∧
        RunHeld q (resultOf (run.log.inside 6))) 0

theorem listHolds : ListHolds := by
  intro ⟨p0, p1, p2, p3, p4, p5, p6, ⟨⟩⟩ ⟨x0, x1, x2, x3, x4, x5, x6, ⟨⟩⟩ device fuel
  have h := AllWith.allSoundWith specs (p0, p1, p2, p3, p4, p5, p6, ()) (x0, x1, x2, x3, x4, x5, x6, ()) 6
    (fun R => ∃ q, Core.Onsite.wiped.paramsIn p6 x6 = .ok q ∧ RunHeld q R) 0
  exact h.2.2.2.2.2.2.1 rfl (by decide) (fun device fuel => listedHolds p6 x6 device fuel)
    ⟨fun _ _ hi hp => communication_apart_wiped hi hp, fun _ _ hi hp => policy_apart_wiped hi hp,
      fun _ _ hi hp => space_apart_wiped hi hp, fun _ _ hi hp => work_apart_wiped hi hp,
      fun _ _ hi hp => bandwidth_apart_wiped hi hp, fun _ _ hi hp => sampled_apart_wiped hi hp,
      fun h => absurd rfl h, trivial⟩ device fuel

theorem runHeld_prefix {pp : MemoryAttester.WipeSpec.Params} {X Y : Log} (h : ∃ C, X.of .verifier ++ C = Y.of .verifier)
    (hX : RunHeld pp { log := X }) : RunHeld pp { log := Y } := by
  obtain ⟨s, e, hs, he, rest⟩ := hX
  exact ⟨s, e, Properties.Remote.message_prefix h hs, Properties.Remote.message_prefix h he, rest⟩

theorem onsiteHolds : OnsiteHolds := fun pp x device fuel =>
  onsiteSound 6
    (fun pp x R => ∃ q, Core.Onsite.wiped.paramsIn pp.2.2.2.2.2.2.1 (x.stated Core.Onsite.wiped.hosted.spec.id) = .ok q ∧
      RunHeld q R)
    (fun _ _ _ _ h ⟨q, hq, hR⟩ => ⟨q, hq, runHeld_prefix h hR⟩)
    (fun pp _ device fuel => listHolds pp _ device fuel) pp x device fuel

end Properties.Onsite.Wipe
