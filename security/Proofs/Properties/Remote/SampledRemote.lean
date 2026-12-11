module

public import Properties.Remote.Sampled
public import Proofs.Properties.Remote.Sampled
public import Proofs.Properties.Remote.PolicyRemote

/-!
# Remote's spec is sound for SPOT's run: the proofs

SPOT's entry is its run on the statement's outputs, with the readers' check after it, so an accepting last move of it
is one of SPOT's run (`Properties.Remote.Policy.entry_accepted`), which gives `RunHeld` (`runHeld_of_accepted`); as
any list holds it, the entry is sound at the parameters it takes (`Properties.Remote.listedSound`, `listedHoldsOf`),
and as remote's does, which is `listedHolds`. SPOT's entry uses none of the ids the policy's and Pearl+'s use (`Properties.Remote.policy_apart_sampled`,
`Properties.Remote.work_apart_sampled`), so the list is sound for it (`Core.Spec.AllWith.allSoundWith`, `listHolds`),
and remote's spec, which says the list's statement first, too, since what the verifier holds of a run it holds of every
run of which it holds more (`runHeld_prefix`, `Properties.Remote.remoteSound`, `remoteHolds`). Each takes
`CallerCheckSound`, as `Properties.Remote.SecurityProofs.stage_held` does.
-/

@[expose] public section

namespace Properties.Remote.Sampled

open Core Core.Spec VStar.Recursive
open Lean (Json)

/-- **SPOT's entry, as a list whose subprotocols `same` commit to one record and which `ties` tie holds it, is sound at
0** for `RunHeld` of its run up to its bit at the parameters it takes from the statement, on every device family and
for every fuel. -/
theorem listedHoldsOf (hm : CallerCheckSound) (same : List String) (ties : List Composition.Tie) (pp : Json)
    (x : Composition.Stated) (device : Party → Nat → Capabilities) (fuel : Nat) :
    (Remote.V1.sampledOf same ties).listed.spec.SoundFor pp x device fuel
      (fun run => ∃ q, (Remote.V1.sampledOf same ties).paramsIn pp x = .ok q ∧ RunHeld q (resultOf run.log)) 0 :=
  listedSound (Remote.V1.sampledOf same ties) (fun q _ R => RunHeld q R)
    (fun q x => soundOfAccepted (Remote.V1.sampledOf same ties).hosted.spec q x (RunHeld q) fun _ hA => by
      simp only [Remote.V1.sampledOf, Composition.Entry.ofRun] at hA
      exact runHeld_of_accepted hm (Policy.entry_accepted SampledRun.spec _root_.id _ _ q x _ hA)) pp x device fuel

theorem listedHolds (hm : CallerCheckSound) : ListedHolds := listedHoldsOf hm Remote.V1.tied Remote.V1.ties

theorem listHolds (hm : CallerCheckSound) : ListHolds := by
  intro ⟨p0, p1, p2, ⟨⟩⟩ ⟨x0, x1, x2, ⟨⟩⟩ device fuel
  have h := AllWith.allSoundWith Policy.specs (p0, p1, p2, ()) (x0, x1, x2, ()) 2
    (fun R => ∃ q, sampled.paramsIn p2 x2 = .ok q ∧ RunHeld q R) 0
  exact h.2.2.1 rfl (by decide) (fun device fuel => listedHolds hm p2 x2 device fuel)
    ⟨fun _ _ hi hp => policy_apart_sampled hi hp, fun _ _ hi hp => work_apart_sampled hi hp, fun h => absurd rfl h,
      trivial⟩ device fuel

theorem runHeld_prefix {pp : ByteArray} {X Y : Log} (h : ∃ C, X.of .verifier ++ C = Y.of .verifier)
    (hX : RunHeld pp { log := X }) : RunHeld pp { log := Y } := by
  obtain ⟨r, c, e, hr, hc, he, rest⟩ := hX
  exact ⟨r, c, e, message_prefix h hr, message_prefix h hc, message_prefix h he, rest⟩

theorem remoteHolds (hm : CallerCheckSound) : RemoteHolds := fun pp x device fuel =>
  remoteSound 2 (fun pp x R => ∃ q, sampled.paramsIn pp.2.2.1 (x.stated sampled.hosted.spec.id) = .ok q ∧ RunHeld q R)
    (fun _ _ _ _ h ⟨q, hq, hR⟩ => ⟨q, hq, runHeld_prefix h hR⟩)
    (fun pp _ device fuel => listHolds hm pp _ device fuel) pp x device fuel

end Properties.Remote.Sampled
