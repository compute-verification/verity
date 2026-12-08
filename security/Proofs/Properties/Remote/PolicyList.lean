module

public import Proofs.Properties.Remote.Policy
public import Proofs.Properties.Spec.ListWithFuel

/-!
# The list of remote's entries is sound for the policy's run: the proofs

Each entry as the list holds it takes its parameters and its statement from the list's (`Core.Spec.taking`), so it uses
only what its own spec uses at some parameters and statement (`uses_taking`). The policy's entry uses its own id alone
(`uses_policy`); Pearl+'s uses its own, that of `over(matmul)` and that of one matrix multiplication (`uses_work`), and
SPOT's its own (`uses_sampled`), none of them the policy's. The policy's entry is sound at the parameters it takes
(`listedHolds`, by `Core.Spec.takingSound` and `entryHolds`, or `Core.Spec.takingRefused` where it takes none), and
among the prover's, so the list is sound for it (`Core.Spec.ListWith.listSoundWith`).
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

/-- What a spec taking its parameters and its statement from others uses, its own spec uses at some of them. -/
theorem uses_taking {S : Spec} {P X : Type} {each : P → X → Flock.V (S.Params × S.Statement)} {pp : P} {x : X}
    {i : String} (h : Uses (S.taking S.id each) pp x i) : i = S.id ∨ ∃ pp' x', Names i (S.order pp' x') := by
  rcases h with h | h
  · exact .inl h
  · simp only [Spec.taking] at h
    split at h
    · exact .inr ⟨_, _, h⟩
    · exact absurd h not_names_last

/-- An entry as its list holds it uses its own id, or what its spec's order names at some parameters and statement. -/
theorem uses_listed {e : Composition.Entry} {pp : Json} {x : Composition.Stated} {i : String}
    (h : Uses e.listed.spec pp x i) : i = e.hosted.spec.id ∨ ∃ pp' x', Uses e.hosted.spec pp' x' i := by
  rcases uses_taking h with h | ⟨pp', x', h⟩
  · exact .inl h
  · exact .inr ⟨pp', x', .inr h⟩

theorem uses_entry {pp : entry.Params} {x : entry.Statement} {i : String} (h : Uses entry pp x i) :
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

theorem uses_policy {pp : Json} {x : Composition.Stated} {i : String} (h : Uses policy.listed.spec pp x i) :
    i = InferenceOnlyVerifier.Protocol.protocolId := by
  rcases uses_listed h with h | ⟨_, _, h⟩
  · exact h
  · exact uses_entry h

theorem uses_spec_work {pp : (Remote.V1.workOf Remote.V1.tied Remote.V1.ties).hosted.spec.Params}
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

theorem uses_work {pp : Json} {x : Composition.Stated} {i : String}
    (h : Uses (Remote.V1.workOf Remote.V1.tied Remote.V1.ties).listed.spec pp x i) :
    i = PouwVerifier.PearlPlus.Protocol.protocolId ∨ i = PouwVerifier.PearlPlus.MatmulSpec.over.id ∨
      i = PouwVerifier.PearlPlus.MatmulSpec.ID := by
  rcases uses_listed h with h | ⟨_, _, h⟩
  · exact .inl h
  · exact uses_spec_work h

theorem uses_spec_sampled {pp : (Remote.V1.sampledOf Remote.V1.tied Remote.V1.ties).hosted.spec.Params}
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

theorem uses_sampled {pp : Json} {x : Composition.Stated} {i : String}
    (h : Uses (Remote.V1.sampledOf Remote.V1.tied Remote.V1.ties).listed.spec pp x i) :
    i = VStar.Recursive.Sampled.PROTOCOL := by
  rcases uses_listed h with h | ⟨_, _, h⟩
  · exact h
  · exact uses_spec_sampled h

/-- The policy's parameters and statement, as its entry in remote's list takes them (`Core.Composition.Entry.listed`). -/
abbrev policyEach (pp : Json) (x : Composition.Stated) : Flock.V (entry.Params × entry.Statement) := do
  pure (← policy.paramsIn pp x, policy.stated x)

/-- **The policy's entry, as remote's list holds it, is sound at 0** for `RunHeld` of its run up to its bit at the
parameters it takes from the statement, on every device family and for every fuel. -/
theorem listedHolds (pp : Json) (x : Composition.Stated) (device : Party → Nat → Device) (fuel : Nat) :
    policy.listed.spec.SoundFor pp x device fuel
      (fun run => ∃ q, policy.paramsIn pp x = .ok q ∧ RunHeld q (resultOf run.log)) 0 := by
  obtain ⟨q, hq⟩ | ⟨why, hq⟩ : (∃ q, policy.paramsIn pp x = .ok q) ∨ ∃ why, policy.paramsIn pp x = .error why := by
    cases policy.paramsIn pp x
    · exact .inr ⟨_, rfl⟩
    · exact .inl ⟨_, rfl⟩
  · have h := takingSound entry policyEach pp x q (policy.stated x) device fuel _ 0
      (by show (do pure (← policy.paramsIn pp x, policy.stated x) : Flock.V _) = _; rw [hq]; rfl)
      (entryHolds q (policy.stated x) device fuel)
    exact soundForMono (entry.taking entry.id policyEach) pp x device fuel (fun run => RunHeld q (resultOf run.log))
      (fun run => ∃ q, policy.paramsIn pp x = .ok q ∧ RunHeld q (resultOf run.log)) 0 0 (fun _ h => ⟨q, hq, h⟩)
      le_rfl h
  · refine takingRefused entry entry.id policyEach pp x why device fuel _ ?_
    show (do pure (← policy.paramsIn pp x, policy.stated x) : Flock.V _) = _
    rw [hq]; rfl

/-- Remote's three entries' specs, as its list holds them: the policy's, Pearl+'s and SPOT's. -/
abbrev specs : List Spec := Hosteds.specs (Remote.V1.entries.map Composition.Entry.listed)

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
