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
(`runHeld_of_accepted`); as remote's list holds it, the entry is sound at the parameters it takes
(`Properties.Remote.listedSound`), which is `listedHolds`. Pearl+'s entry uses none of the ids the policy's and SPOT's
use (`Properties.Remote.uses_work`), so the list is sound for it (`Core.Spec.ListWith.listSoundWith`, `listHolds`),
and remote's spec, which says the list's statement first, too, since what the verifier holds of a run it holds of
every run of which it holds more (`runHeld_prefix`, `Properties.Remote.remoteSound`, `remoteHolds`).

The same holds of `MembersHeld`: the run after serving is sound for it of its run up to its bit
(`membersHold_result`), so Pearl+'s entry, whose last round also holds the readers' check, is too
(`Core.Spec.alsoSound`); then as for `RunHeld` (`listedMembersHold`, `listMembersHold`, `membersHeld_prefix`,
`remoteMembersHold`).
-/

@[expose] public section

namespace Properties.Remote.Work

open Core Core.Spec PouwVerifier.PearlPlus
open Lean (Json)

theorem listedHolds : ListedHolds := fun pp x device fuel =>
  listedSound work (fun q x R => RunHeld q x.outputs R)
    (fun q x => soundOfAccepted work.hosted.spec q x (RunHeld q x.outputs) fun _ hA => by
      simp only [work, Remote.V1.workOf, Composition.Entry.ofRun] at hA
      exact runHeld_of_accepted (Policy.entry_accepted spec _root_.id _ _ q x _ hA)) pp x device fuel

theorem listHolds : ListHolds := by
  intro ⟨p0, p1, p2, ⟨⟩⟩ ⟨x0, x1, x2, ⟨⟩⟩ device fuel
  have h := ListWith.listSoundWith Policy.specs (p0, p1, p2, ()) (x0, x1, x2, ()) 1
    (fun R => ∃ q, work.paramsIn p1 x1 = .ok q ∧ RunHeld q x1.outputs R) 0
  refine h.2.1 rfl (by decide) (fun device fuel => listedHolds p1 x1 device fuel)
    ⟨?_, fun h => absurd rfl h, ?_, trivial⟩ device fuel
  · intro _ i hi hp
    rw [uses_policy hi] at hp
    rcases uses_work hp with h | h | h <;> exact absurd h (by decide)
  · intro _ i hi hp
    rw [uses_sampled hi] at hp
    rcases uses_work hp with h | h | h <;> exact absurd h (by decide)

/-- A message of a log is the same message of every log it begins. -/
theorem message_prefix {X Y : Log} (h : ∃ C, X ++ C = Y) {k : Nat} {e : Entry} (hk : X.message k = some e) :
    Y.message k = some e := by
  obtain ⟨C, rfl⟩ := h
  rw [message_append_of C (by simp [hk])]
  exact hk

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

theorem listedMembersHold : ListedMembersHold := fun pp x device fuel =>
  listedSound work (fun q _ R => MembersHeld q R)
    (fun q x device fuel => by
      simp only [work, Remote.V1.workOf, Composition.Entry.ofRun, Composition.entry]
      exact alsoSound (spec.on spec.id fun x : Composition.Stated => x.outputs) _ q x device fuel _ 0
        (membersHold_result q x.outputs device fuel))
    pp x device fuel

theorem listMembersHold : ListMembersHold := by
  intro ⟨p0, p1, p2, ⟨⟩⟩ ⟨x0, x1, x2, ⟨⟩⟩ device fuel
  have h := ListWith.listSoundWith Policy.specs (p0, p1, p2, ()) (x0, x1, x2, ()) 1
    (fun R => ∃ q, work.paramsIn p1 x1 = .ok q ∧ MembersHeld q R) 0
  refine h.2.1 rfl (by decide) (fun device fuel => listedMembersHold p1 x1 device fuel)
    ⟨?_, fun h => absurd rfl h, ?_, trivial⟩ device fuel
  · intro _ i hi hp
    rw [uses_policy hi] at hp
    rcases uses_work hp with h | h | h <;> exact absurd h (by decide)
  · intro _ i hi hp
    rw [uses_sampled hi] at hp
    rcases uses_work hp with h | h | h <;> exact absurd h (by decide)

theorem membersHeld_prefix {pp : RunSpec.After} {X Y : Log} (h : ∃ C, X.of .verifier ++ C = Y.of .verifier)
    (hX : MembersHeld pp { log := X }) : MembersHeld pp { log := Y } := by
  obtain ⟨C, hC⟩ := h
  have hin : ∀ j, ∃ C', ((X.inside RunSpec.MATMULS).inside j).of .verifier ++ C' =
      ((Y.inside RunSpec.MATMULS).inside j).of .verifier := fun j =>
    ⟨(C.inside RunSpec.MATMULS).inside j, by simp only [← ListSim.of_inside, ← hC, inside_append]⟩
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
