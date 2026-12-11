module

public import Properties.Remote.Work
public import Proofs.Properties.Remote.Work
public import Proofs.Properties.Remote.PolicyRemote
public import Proofs.Properties.Remote.WorkMembers
public import Proofs.Properties.Spec.Also

/-!
# Remote's spec is sound for Pearl+'s run: the proofs

Pearl+'s entry is its run after serving on the statement's outputs, with the readers' check after it, so an accepting
last move of it is one of the run after serving (`Properties.Remote.Policy.entry_accepted`), which gives `RunHeld`
(`runHeld_of_accepted`); as any list holds it, the entry is sound at the parameters it takes
(`Properties.Remote.listedSound`, `listedHoldsOf`), and as remote's does, which is `listedHolds`. Pearl+'s entry uses none of the ids the policy's and SPOT's
use (`Properties.Remote.policy_apart_work`, `Properties.Remote.work_apart_sampled`), so the list is sound for it
(`Core.Spec.AllWith.allSoundWith`, `listHolds`), and remote's spec, which says the list's statement first, too, since
what the verifier holds of a run it holds of every run of which it holds more (`runHeld_prefix`,
`Properties.Remote.remoteSound`, `remoteHolds`).

The same holds of `MembersHeld`: the run after serving is sound for it of its run up to its bit
(`membersHold_result`), so Pearl+'s entry, whose last round also holds the readers' check, is too
(`Core.Spec.alsoSound`, in any list `listedMembersHoldOf`); then as for `RunHeld` (`listedMembersHold`, `listMembersHold`, `membersHeld_prefix`,
`remoteMembersHold`).
-/

@[expose] public section

namespace Properties.Remote.Work

open Core Core.Spec PouwVerifier.PearlPlus
open Lean (Json)

/-- **Pearl+'s entry, as a list whose subprotocols `same` commit to one record and which `ties` tie holds it, is sound
at 0** for `RunHeld` of its run up to its bit at the parameters it takes from the statement, on the statement's
outputs, on every device family and for every fuel. -/
theorem listedHoldsOf (same : List String) (ties : List Composition.Tie) (pp : Json) (x : Composition.Stated)
    (device : Party → Nat → Capabilities) (fuel : Nat) :
    (Remote.V1.workOf same ties).listed.spec.SoundFor pp x device fuel
      (fun run => ∃ q, (Remote.V1.workOf same ties).paramsIn pp x = .ok q ∧
        RunHeld q x.outputs (resultOf run.log)) 0 :=
  listedSound (Remote.V1.workOf same ties) (fun q x R => RunHeld q x.outputs R)
    (fun q x => soundOfAccepted (Remote.V1.workOf same ties).hosted.spec q x (RunHeld q x.outputs) fun _ hA => by
      simp only [Remote.V1.workOf, Composition.Entry.ofRun] at hA
      exact runHeld_of_accepted (Policy.entry_accepted spec _root_.id _ _ q x _ hA)) pp x device fuel

theorem listedHolds : ListedHolds := listedHoldsOf Remote.V1.tied Remote.V1.ties

theorem listHolds : ListHolds := by
  intro ⟨p0, p1, p2, ⟨⟩⟩ ⟨x0, x1, x2, ⟨⟩⟩ device fuel
  have h := AllWith.allSoundWith Policy.specs (p0, p1, p2, ()) (x0, x1, x2, ()) 1
    (fun R => ∃ q, work.paramsIn p1 x1 = .ok q ∧ RunHeld q x1.outputs R) 0
  exact h.2.1 rfl (by decide) (fun device fuel => listedHolds p1 x1 device fuel)
    ⟨fun _ _ hi hp => policy_apart_work hi hp, fun h => absurd rfl h, fun _ _ hi hp => work_apart_sampled hp hi,
      trivial⟩ device fuel

theorem runHeld_prefix {pp : RunSpec.After} {x : Json} {X Y : Log} (h : ∃ C, X.of .verifier ++ C = Y.of .verifier)
    (hX : RunHeld pp x { log := X }) : RunHeld pp x { log := Y } := by
  obtain ⟨C, hC⟩ := h
  have hm : ∀ {k e}, (X.of .verifier).message k = some e → (Y.of .verifier).message k = some e :=
    message_prefix ⟨C, hC⟩
  obtain ⟨p, c, pl, ⟨kept, sent, coins, opening, hk, hs, hc, ho, rest⟩, hpl, claimed, claims, hcl, hcls,
    ⟨e, he, hacc⟩, hplaced, hs'⟩ := hX
  exact ⟨p, c, pl, ⟨kept, sent, coins, opening, hm hk, hm hs, hm hc, hm ho, rest⟩, hpl, claimed, claims, hm hcl, hcls,
    ⟨e, hC ▸ Array.mem_append_left C he, hacc⟩, hplaced, hs'⟩

theorem remoteHolds : RemoteHolds := fun pp x device fuel =>
  remoteSound 1 (fun pp x R => ∃ q, work.paramsIn pp.2.1 (x.stated work.hosted.spec.id) = .ok q ∧
      RunHeld q (x.stated work.hosted.spec.id).outputs R)
    (fun _ _ _ _ h ⟨q, hq, hR⟩ => ⟨q, hq, runHeld_prefix h hR⟩) (fun pp _ device fuel => listHolds pp _ device fuel)
    pp x device fuel

/-- **Pearl+'s entry, as a list whose subprotocols `same` commit to one record and which `ties` tie holds it, is sound
at 0 for each matrix multiplication inside**: for `MembersHeld` of its run up to its bit at the parameters it takes
from the statement, on every device family and for every fuel. -/
theorem listedMembersHoldOf (same : List String) (ties : List Composition.Tie) (pp : Json) (x : Composition.Stated)
    (device : Party → Nat → Capabilities) (fuel : Nat) :
    (Remote.V1.workOf same ties).listed.spec.SoundFor pp x device fuel
      (fun run => ∃ q, (Remote.V1.workOf same ties).paramsIn pp x = .ok q ∧ MembersHeld q (resultOf run.log)) 0 :=
  listedSound (Remote.V1.workOf same ties) (fun q _ R => MembersHeld q R)
    (fun q x device fuel => by
      simp only [Remote.V1.workOf, Composition.Entry.ofRun, Composition.entry]
      exact alsoSound (spec.on spec.id fun x : Composition.Stated => x.outputs) _ q x device fuel _ 0
        (membersHold_result q x.outputs device fuel))
    pp x device fuel

theorem listedMembersHold : ListedMembersHold := listedMembersHoldOf Remote.V1.tied Remote.V1.ties

theorem listMembersHold : ListMembersHold := by
  intro ⟨p0, p1, p2, ⟨⟩⟩ ⟨x0, x1, x2, ⟨⟩⟩ device fuel
  have h := AllWith.allSoundWith Policy.specs (p0, p1, p2, ()) (x0, x1, x2, ()) 1
    (fun R => ∃ q, work.paramsIn p1 x1 = .ok q ∧ MembersHeld q R) 0
  exact h.2.1 rfl (by decide) (fun device fuel => listedMembersHold p1 x1 device fuel)
    ⟨fun _ _ hi hp => policy_apart_work hi hp, fun h => absurd rfl h, fun _ _ hi hp => work_apart_sampled hp hi,
      trivial⟩ device fuel

theorem membersHeld_prefix {pp : RunSpec.After} {X Y : Log} (h : ∃ C, X.of .verifier ++ C = Y.of .verifier)
    (hX : MembersHeld pp { log := X }) : MembersHeld pp { log := Y } := by
  obtain ⟨C, hC⟩ := h
  have hin : ∀ j, ∃ C', ((X.inside RunSpec.MATMULS).inside j).of .verifier ++ C' =
      ((Y.inside RunSpec.MATMULS).inside j).of .verifier := fun j =>
    ⟨(C.inside RunSpec.MATMULS).inside j, by simp only [← AllSim.of_inside, ← hC, inside_append]⟩
  obtain ⟨p, c, pl, ⟨kept, sent, coins, opening, hk, hs, hc, ho, rest⟩, claimed, claims, hcl, hcls, hall⟩ := hX
  refine ⟨p, c, pl, ⟨kept, sent, coins, opening, message_prefix ⟨C, hC⟩ hk, message_prefix ⟨C, hC⟩ hs,
    message_prefix ⟨C, hC⟩ hc, message_prefix ⟨C, hC⟩ ho, rest⟩, claimed, claims, message_prefix ⟨C, hC⟩ hcl, hcls,
    fun j hj => ?_⟩
  obtain ⟨files, hf, rest'⟩ := hall j hj
  exact ⟨files, message_prefix (hin j) hf, rest'⟩

theorem remoteMembersHold : RemoteMembersHold := fun pp x device fuel =>
  remoteSound 1 (fun pp x R => ∃ q, work.paramsIn pp.2.1 (x.stated work.hosted.spec.id) = .ok q ∧ MembersHeld q R)
    (fun _ _ _ _ h ⟨q, hq, hR⟩ => ⟨q, hq, membersHeld_prefix h hR⟩)
    (fun pp _ device fuel => listMembersHold pp _ device fuel) pp x device fuel

end Properties.Remote.Work
