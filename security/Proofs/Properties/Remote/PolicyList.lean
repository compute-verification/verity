module

public import Proofs.Properties.Remote.Policy
public import Proofs.Properties.Spec.ListWithFuel

/-!
# The list of remote's entries is sound for the policy's run: the proofs

The policy's entry uses its own id alone (`uses_policy`); Pearl+'s uses its own, that of `over(matmul)` and that of one
matrix multiplication (`uses_work`), and SPOT's its own (`uses_sampled`), none of them the policy's. With the policy's
entry sound (`entryHolds`) and among the prover's, the list is sound for it (`Core.Spec.ListWith.listSoundWith`).
-/

@[expose] public section

namespace Properties.Remote.Policy

open Core Core.Spec
open Lean (Json)

theorem names_round {i : String} {W : Type} {m : Message W} {next : Option ByteArray → Order W}
    (h : Names i (Order.round m next)) : ∃ r, Names i (next r) := by
  cases h
  exact ⟨_, ‹_›⟩

theorem not_names_last {i : String} {W : Type} {check : View Unit → Flock.V Unit} :
    ¬ Names i (Order.last check : Order W) := by
  intro h
  cases h

theorem names_run {i : String} {W W' : Type} {id : String} {input : W → Held → W'} {parties : List Party}
    {inner : Order W'} {next : Order W} (h : Names i (Order.run id input parties inner next)) :
    i = id ∨ Names i inner ∨ Names i next := by
  cases h
  · exact .inl rfl
  · exact .inr (.inl ‹_›)
  · exact .inr (.inr ‹_›)

theorem names_also {i : String} {W : Type} (extra : View Unit → Flock.V Unit) (O : Order W) :
    Names i (O.also extra) → Names i O := by
  induction O with
  | round m next ih =>
    intro h
    rw [Order.also] at h
    obtain ⟨r, h⟩ := names_round h
    exact .round m next r (ih r h)
  | run id input parties inner next _ ihn =>
    intro h
    rw [Order.also] at h
    rcases names_run h with rfl | h | h
    · exact .here input parties inner next
    · exact .inner id input parties inner next h
    · exact .next id input parties inner next (ihn h)
  | last check =>
    intro h
    rw [Order.also] at h
    exact absurd h not_names_last

/-- A run of `S` for each member names `S`'s id, an id that `S`'s order names, or one that `next` names. -/
theorem names_each {i : String} (S : Spec) (pp : S.Params) {W : Type} (input : W → Nat → S.Input) (next : Order W)
    (L : List (S.Statement × Nat)) :
    Names i (L.foldr (fun (x, k) rest => S.run pp x (fun w => input w k) rest) next) →
      i = S.id ∨ (∃ x, Names i (S.order pp x)) ∨ Names i next := by
  induction L with
  | nil => exact fun h => .inr (.inr h)
  | cons a L ih =>
    intro h
    rcases names_run h with h | h | h
    · exact .inl h
    · exact .inr (.inl ⟨_, h⟩)
    · exact ih h

theorem uses_policy {pp : entry.Params} {x : entry.Statement} {i : String} (h : Uses entry pp x i) :
    i = InferenceOnlyVerifier.Protocol.protocolId := by
  rcases h with h | h
  · exact h
  · exfalso
    have h := names_also _ _ h
    obtain ⟨_, h⟩ := names_round h
    obtain ⟨_, h⟩ := names_round h
    simp only [Protocol.ending, ite_true] at h
    obtain ⟨_, h⟩ := names_round h
    exact not_names_last h

theorem uses_work {pp : (Remote.V1.workOf Remote.V1.tied Remote.V1.ties).hosted.spec.Params}
    {x : (Remote.V1.workOf Remote.V1.tied Remote.V1.ties).hosted.spec.Statement} {i : String}
    (h : Uses (Remote.V1.workOf Remote.V1.tied Remote.V1.ties).hosted.spec pp x i) :
    i = PouwVerifier.PearlPlus.Protocol.protocolId ∨ i = PouwVerifier.PearlPlus.MatmulSpec.over.id ∨
      i = PouwVerifier.PearlPlus.MatmulSpec.ID := by
  rcases h with h | h
  · exact .inl h
  · have h := names_also _ _ h
    simp only [PouwVerifier.PearlPlus.RunSpec.afterServingHosted, PouwVerifier.PearlPlus.RunSpec.afterServing] at h
    obtain ⟨_, h⟩ := names_round h
    split at h
    · exact absurd h not_names_last
    obtain ⟨_, h⟩ := names_round h
    obtain ⟨_, h⟩ := names_round h
    obtain ⟨_, h⟩ := names_round h
    obtain ⟨_, h⟩ := names_round h
    split at h
    · exact absurd h not_names_last
    obtain ⟨_, h⟩ := names_round h
    split at h
    · exact absurd h not_names_last
    rcases names_run h with h | h | h
    · exact .inr (.inl h)
    · rcases names_each _ _ _ _ _ h with h | ⟨_, h⟩ | h
      · exact .inr (.inr h)
      · obtain ⟨_, h⟩ := names_round h
        exact absurd h not_names_last
      · exact absurd h not_names_last
    · exact absurd h not_names_last

theorem uses_sampled {pp : (Remote.V1.sampledOf Remote.V1.tied Remote.V1.ties).hosted.spec.Params}
    {x : (Remote.V1.sampledOf Remote.V1.tied Remote.V1.ties).hosted.spec.Statement} {i : String}
    (h : Uses (Remote.V1.sampledOf Remote.V1.tied Remote.V1.ties).hosted.spec pp x i) :
    i = VStar.Recursive.Sampled.PROTOCOL := by
  rcases h with h | h
  · exact h
  · exfalso
    have h := names_also _ _ h
    simp only [VStar.Recursive.SampledRun.hosted, VStar.Recursive.SampledRun.spec] at h
    obtain ⟨_, h⟩ := names_round h
    split at h
    · exact not_names_last h
    obtain ⟨_, h⟩ := names_round h
    obtain ⟨_, h⟩ := names_round h
    obtain ⟨_, h⟩ := names_round h
    exact not_names_last h

/-- Remote's three entries' specs: the policy's, Pearl+'s and SPOT's. -/
abbrev specs : List Spec := Hosteds.specs (Remote.V1.entries.map Composition.Entry.hosted)

/-- **The list of remote's entries is sound at 0** for `RunHeld` of the policy's run inside it, up to its bit, on
every device family and for every fuel. -/
def ListHolds : Prop :=
  ∀ (pp : (Spec.list specs).Params) (x : (Spec.list specs).Statement) (device : Party → Nat → Device) (fuel : Nat),
    (Spec.list specs).SoundFor pp x device fuel (fun run => RunHeld pp.1 (resultOf (run.log.inside 0))) 0

theorem listHolds : ListHolds := by
  intro ⟨p0, p1, p2, ⟨⟩⟩ ⟨x0, x1, x2, ⟨⟩⟩ device fuel
  have h := ListWith.listSoundWith specs (p0, p1, p2, ()) (x0, x1, x2, ()) 0 (RunHeld p0) 0
  refine h.1 rfl (by decide) (fun device fuel => entryHolds p0 x0 device fuel) ⟨fun h => absurd rfl h, ?_, ?_, trivial⟩
    device fuel
  · intro _ i hi hp
    rw [uses_policy hp] at hi
    rcases uses_work hi with h | h | h <;> exact absurd h (by decide)
  · intro _ i hi hp
    rw [uses_policy hp] at hi
    exact absurd (uses_sampled hi) (by decide)

end Properties.Remote.Policy
