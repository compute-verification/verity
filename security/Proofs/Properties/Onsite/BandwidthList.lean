module

public import Proofs.Properties.Onsite.Apart
public import Proofs.Properties.Onsite.Bandwidth
public import Proofs.Properties.Onsite.Adaptive
public import Proofs.Properties.Spec.AllWithFuel

/-!
# The list of on site's entries, and on site's spec, are sound for PoUB's run: the proofs

No other entry of on site's list uses an id PoUB's uses (`Properties.Onsite.communication_apart_bandwidth`,
`policy_apart_bandwidth`, `bandwidth_apart_space`, `work_apart_bandwidth`, `bandwidth_apart_sampled` and
`bandwidth_apart_wiped`), so the list is sound for what PoUB's entry, as the list holds it, is sound for
(`bandwidthList`, by `Core.Spec.AllWith.allSoundWith`). PoUB's entry is sound at the parameters it takes
(`listedHolds`, by `Properties.Remote.listedSound` and `entryHolds`), so the list is sound for it (`listHolds`). On
site's spec says the statement first and has the attesters among its parties, so it is sound for the same of the list's
run at place 2 (`onsiteHolds`, by `Properties.Onsite.onsiteSound`).
-/

@[expose] public section

namespace Properties.Onsite.Bandwidth

open Core Core.Spec
open Lean (Json)

/-- **The list of on site's entries is sound at 0 for `G` of PoUB's run inside it**, at place 4, at the parameters
PoUB's entry takes from its statement, where that entry, as on site's list holds it, is sound at 0 for `G` of its
run. -/
theorem bandwidthList (G : Core.Onsite.bandwidth.hosted.spec.Params → Composition.Stated → Run → Prop)
    (hG : ∀ pp x device fuel, Core.Onsite.bandwidth.listed.spec.SoundFor pp x device fuel
      (fun run => ∃ q, Core.Onsite.bandwidth.paramsIn pp x = .ok q ∧ G q x (resultOf run.log)) 0)
    (pp : (Spec.all specs).Params) (x : (Spec.all specs).Statement) (device : Party → Nat → Capabilities) (fuel : Nat) :
    (Spec.all specs).SoundFor pp x device fuel
      (fun run => ∃ q, Core.Onsite.bandwidth.paramsIn pp.2.2.2.2.1 x.2.2.2.2.1 = .ok q ∧
        G q x.2.2.2.2.1 (resultOf (run.log.inside 4))) 0 := by
  obtain ⟨p0, p1, p2, p3, p4, p5, p6, ⟨⟩⟩ := pp
  obtain ⟨x0, x1, x2, x3, x4, x5, x6, ⟨⟩⟩ := x
  have h := AllWith.allSoundWith specs (p0, p1, p2, p3, p4, p5, p6, ()) (x0, x1, x2, x3, x4, x5, x6, ()) 4
    (fun R => ∃ q, Core.Onsite.bandwidth.paramsIn p4 x4 = .ok q ∧ G q x4 R) 0
  exact h.2.2.2.2.1 rfl (by decide) (hG p4 x4)
    ⟨fun _ _ hi hp => communication_apart_bandwidth hi hp, fun _ _ hi hp => policy_apart_bandwidth hi hp,
      fun _ _ hi hp => bandwidth_apart_space hp hi, fun _ _ hi hp => work_apart_bandwidth hi hp,
      fun h => absurd rfl h, fun _ _ hi hp => bandwidth_apart_sampled hp hi,
      fun _ _ hi hp => bandwidth_apart_wiped hp hi, trivial⟩ device fuel

/-- **PoUB's entry, as on site's list holds it, is sound at 0** for `RunHeld` of its run up to its bit at the
parameters it takes from the statement, on the outputs the statement states, on every device family and for every
fuel. -/
theorem listedHolds (pp : Json) (x : Composition.Stated) (device : Party → Nat → Capabilities) (fuel : Nat) :
    Core.Onsite.bandwidth.listed.spec.SoundFor pp x device fuel
      (fun run => ∃ q, Core.Onsite.bandwidth.paramsIn pp x = .ok q ∧ RunHeld q x.outputs (resultOf run.log)) 0 :=
  Properties.Remote.listedSound Core.Onsite.bandwidth (fun q x R => RunHeld q x.outputs R)
    (fun q x => entryHolds q x) pp x device fuel

/-- **The list of on site's entries is sound at 0** for `RunHeld` of PoUB's run inside it, at place 4, up to its bit,
at the parameters PoUB's entry takes from its statement and on the outputs that statement states, on every device
family and for every fuel. -/
def ListHolds : Prop :=
  ∀ (pp : (Spec.all specs).Params) (x : (Spec.all specs).Statement) (device : Party → Nat → Capabilities)
    (fuel : Nat),
    (Spec.all specs).SoundFor pp x device fuel
      (fun run => ∃ q, Core.Onsite.bandwidth.paramsIn pp.2.2.2.2.1 x.2.2.2.2.1 = .ok q ∧
        RunHeld q x.2.2.2.2.1.outputs (resultOf (run.log.inside 4))) 0

theorem listHolds : ListHolds := fun pp x device fuel =>
  bandwidthList (fun q x R => RunHeld q x.outputs R) listedHolds pp x device fuel

theorem runHeld_prefix {pp : Poub.P2RunSpec.Params} {x : Json} {X Y : Log}
    (h : ∃ C, X.of .verifier ++ C = Y.of .verifier) (hX : RunHeld pp x { log := X }) : RunHeld pp x { log := Y } := by
  obtain ⟨hm, rest⟩ := hX
  dsimp only at hm rest ⊢
  have hb : Held.bytes (heldOf pp (Y.of .verifier)) = Held.bytes (heldOf pp (X.of .verifier)) := funext fun k => by
    by_cases hk : VerifierAt pp k
    · obtain ⟨e, he⟩ := hm k hk
      rw [heldOf_bytes_of_at hk (Properties.Remote.message_prefix h he), heldOf_bytes_of_at hk he]
    · rw [heldOf_bytes_of_not hk, heldOf_bytes_of_not hk]
  refine ⟨fun k hk => (hm k hk).imp fun _ he => Properties.Remote.message_prefix h he, ?_⟩
  dsimp only
  rw [case_of_bytes hb]
  exact rest

theorem onsiteHolds : OnsiteHolds := fun pp x device fuel =>
  onsiteSound 4
    (fun pp x R => ∃ q, Core.Onsite.bandwidth.paramsIn pp.2.2.2.2.1
      (x.stated Core.Onsite.bandwidth.hosted.spec.id) = .ok q ∧
      RunHeld q (x.stated Core.Onsite.bandwidth.hosted.spec.id).outputs R)
    (fun _ _ _ _ h ⟨q, hq, hR⟩ => ⟨q, hq, runHeld_prefix h hR⟩)
    (fun pp _ device fuel => listHolds pp _ device fuel) pp x device fuel

end Properties.Onsite.Bandwidth
