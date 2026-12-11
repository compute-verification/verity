module

public import Proofs.Properties.Onsite.Apart
public import Proofs.Properties.Onsite.Communication
public import Proofs.Properties.Onsite.Adaptive
public import Proofs.Properties.Spec.AllWithFuel

/-!
# The list of on site's entries, and on site's spec, are sound for network attestation's run: the proofs

No other entry of on site's list uses an id network attestation's uses (`Properties.Onsite.communication_apart_policy`,
`communication_apart_space`, `communication_apart_work`, `communication_apart_bandwidth`, `communication_apart_sampled`
and `communication_apart_wiped`). Network attestation's entry is sound at the parameters it takes (`listedHolds`, by
`Properties.Remote.listedSound` and `entryHolds`), and among the prover's, so the list is sound for it
(`Core.Spec.AllWith.allSoundWith`). On site's spec says the statement first and has the attesters among its parties,
so it is sound for the same of the list's run at place 2 (`onsiteHolds`, by `Properties.Onsite.onsiteSound`).
-/

@[expose] public section

namespace Properties.Onsite.Communication

open Core Core.Spec
open Lean (Json)

/-- **Network attestation's entry, as on site's list holds it, is sound at 0** for `RunHeld` of its run up to its bit
at the parameters it takes from the statement, on every device family and for every fuel. -/
theorem listedHolds (pp : Json) (x : Composition.Stated) (device : Party → Nat → Capabilities) (fuel : Nat) :
    Core.Onsite.communication.listed.spec.SoundFor pp x device fuel
      (fun run => ∃ q, Core.Onsite.communication.paramsIn pp x = .ok q ∧ RunHeld q (resultOf run.log)) 0 :=
  Properties.Remote.listedSound Core.Onsite.communication (fun q _ R => RunHeld q R) (fun q x => entryHolds q x) pp x
    device fuel

/-- **The list of on site's entries is sound at 0** for `RunHeld` of network attestation's run inside it, at place 0,
up to its bit, at the parameters network attestation's entry takes from its statement, on every device family and for
every fuel. -/
def ListHolds : Prop :=
  ∀ (pp : (Spec.all specs).Params) (x : (Spec.all specs).Statement) (device : Party → Nat → Capabilities)
    (fuel : Nat),
    (Spec.all specs).SoundFor pp x device fuel
      (fun run => ∃ q, Core.Onsite.communication.paramsIn pp.1 x.1 = .ok q ∧
        RunHeld q (resultOf (run.log.inside 0))) 0

theorem listHolds : ListHolds := by
  intro ⟨p0, p1, p2, p3, p4, p5, p6, ⟨⟩⟩ ⟨x0, x1, x2, x3, x4, x5, x6, ⟨⟩⟩ device fuel
  have h := AllWith.allSoundWith specs (p0, p1, p2, p3, p4, p5, p6, ()) (x0, x1, x2, x3, x4, x5, x6, ()) 0
    (fun R => ∃ q, Core.Onsite.communication.paramsIn p0 x0 = .ok q ∧ RunHeld q R) 0
  exact h.1 rfl (by decide) (fun device fuel => listedHolds p0 x0 device fuel)
    ⟨fun h => absurd rfl h, fun _ _ hi hp => communication_apart_policy hp hi,
      fun _ _ hi hp => communication_apart_space hp hi, fun _ _ hi hp => communication_apart_work hp hi,
      fun _ _ hi hp => communication_apart_bandwidth hp hi, fun _ _ hi hp => communication_apart_sampled hp hi,
      fun _ _ hi hp => communication_apart_wiped hp hi, trivial⟩ device fuel

theorem runHeld_prefix {pp : NetworkVerifier.RunSpec.Params} {X Y : Log}
    (h : ∃ C, X.of .verifier ++ C = Y.of .verifier) (hX : RunHeld pp { log := X }) : RunHeld pp { log := Y } := by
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
  onsiteSound 0
    (fun pp x R => ∃ q, Core.Onsite.communication.paramsIn pp.1
      (x.stated Core.Onsite.communication.hosted.spec.id) = .ok q ∧ RunHeld q R)
    (fun _ _ _ _ h ⟨q, hq, hR⟩ => ⟨q, hq, runHeld_prefix h hR⟩)
    (fun pp _ device fuel => listHolds pp _ device fuel) pp x device fuel

end Properties.Onsite.Communication
