import security.Definitions.Protocols.SPOT
import constructions.Common.Count

/-! The sampling design of a sequence of stages, its coverage, and how coverage composes.

    One type of blocks serves every depth and one type of challenges every stage. The stages are the
    sequence of their sets of challenges, each a list whose repetitions are weights. -/
set_option autoImplicit false
namespace Constructions.Spot
open Verity Common
variable {C B : Type}

/-- The blocks selected by the challenges so far, in order. A refusal differs from an empty selection. -/
structure Design (C B : Type) where
  selected : List C → Option (List B)

/-- The design that remains once the first challenge is c. -/
def Design.after (d : Design C B) (c : C) : Design C B := ⟨fun h => d.selected (c :: h)⟩

/-- What the prover can still choose: `bad h` is the set of incorrect blocks at the depth the next
    challenge samples, fixed once the challenges h are known. After each challenge but the last, every
    selected incorrect block has an incorrect child. -/
def Forced (d : Design C B) (kid : B → B → Prop) (stages : Nat) (bad : List C → B → Prop) : Prop :=
  ∀ h c S, h.length + 1 < stages → d.selected (h ++ [c]) = some S →
    ∀ b ∈ S, bad h b → ∃ b', kid b b' ∧ bad (h ++ [c]) b'

/-- The last selection succeeds and holds no incorrect block. -/
def Clean (d : Design C B) (bad : List C → B → Prop) (cs : List C) : Prop :=
  ∃ S, d.selected cs = some S ∧ ∀ b ∈ S, ¬bad cs.dropLast b

/-- COUNT. Whatever the prover chooses from a harmful start, at most n of the sequences of challenges
    end in a selection with no incorrect block. -/
def Coverage (d : Design C B) (kid : B → B → Prop) (coins : List (List C))
    (harmful : (B → Prop) → Prop) (n : Nat) : Prop :=
  ∀ bad : List C → B → Prop, harmful (bad []) → Forced d kid coins.length bad →
    hits (vectors coins) (Clean d bad) ≤ n

/-- Coverage against a relation of children holds against any smaller one. -/
theorem Coverage.kid_mono {d : Design C B} {kid kid' : B → B → Prop} {coins : List (List C)}
    {harmful : (B → Prop) → Prop} {n : Nat} (sub : ∀ b b', kid' b b' → kid b b')
    (coverage : Coverage d kid coins harmful n) : Coverage d kid' coins harmful n :=
  fun bad harm forced => coverage bad harm fun h c S short sel b hb isBad =>
    let ⟨b', child, wrong⟩ := forced h c S short sel b hb isBad
    ⟨b', sub b b' child, wrong⟩

theorem hits_single (cs : List C) (event : List C → Prop) :
    hits (vectors [cs]) event = hits cs fun c => event [c] := by
  rw [← hits_map (fun c => [c])]
  simp [vectors, List.map_eq_flatMap]

/-- **Coverage composes by a sum over the stages.** If the first stage alone leaves at most n₁ of its
    challenges without a selected incorrect block, and after each first challenge the remaining stages
    leave at most n₂ sequences once some selected block has an incorrect child, then all the stages
    leave at most n₁ sequences of the rest for each such first challenge and n₂ for each other one. -/
theorem Coverage.cons {d : Design C B} {kid : B → B → Prop} {cs : List C} {rest : List (List C)}
    {harmful : (B → Prop) → Prop} {n₁ n₂ : Nat} (more : rest ≠ [])
    (first : Coverage d kid [cs] harmful n₁)
    (refuses : ∀ c ∈ cs, d.selected [c] = none → ∀ t, d.selected (c :: t) = none)
    (later : ∀ c ∈ cs, ∀ S, d.selected [c] = some S →
      Coverage (d.after c) kid rest (fun bad => ∃ b ∈ S, ∃ b', kid b b' ∧ bad b') n₂) :
    Coverage d kid (cs :: rest) harmful (n₁ * (vectors rest).length + cs.length * n₂) := by
  intro bad harm forced
  have long : 1 < (cs :: rest).length := by
    cases rest with
    | nil => exact absurd rfl more
    | cons => simp
  have head : hits cs (fun c => Clean d bad [c]) ≤ n₁ := by
    have := first bad harm fun h c S short => absurd short (by simp)
    rwa [hits_single] at this
  refine Nat.le_trans (hits.split _ (b := fun t => Clean d bad (t.take 1))
    (c := fun t => Clean d bad t ∧ ¬Clean d bad (t.take 1)) fun t clean =>
      (Classical.em (Clean d bad (t.take 1))).imp id fun dirty => ⟨clean, dirty⟩) (Nat.add_le_add ?_ ?_)
  · rw [Nat.mul_comm]
    exact count_cols (· :: ·) _ cs n₁ _ fun _ _ => head
  refine count_rows (· :: ·) _ (vectors rest) n₂ cs fun c mem => ?_
  show hits (vectors rest) (fun t => Clean d bad (c :: t) ∧ ¬Clean d bad [c]) ≤ n₂
  by_cases dirty : Clean d bad [c]
  · exact Nat.le_trans (Nat.le_of_eq (hits.zero _ fun _ _ h => h.2 dirty)) (Nat.zero_le _)
  cases sel : d.selected [c] with
  | none =>
    exact Nat.le_trans (Nat.le_of_eq (hits.zero _ fun t _ ⟨⟨S, found, _⟩, _⟩ => by
      rw [refuses c mem sel t] at found; cases found)) (Nat.zero_le _)
  | some S =>
    have ⟨b, hb, isBad⟩ : ∃ b ∈ S, bad [] b := Classical.byContradiction fun none =>
      dirty ⟨S, sel, fun b hb yes => none ⟨b, hb, yes⟩⟩
    obtain ⟨b', child, bad'⟩ := forced [] c S long sel b hb isBad
    refine Nat.le_trans (hits.mono_mem _ fun t ht ⟨clean, _⟩ => ?_)
      (later c mem S sel (fun h => bad (c :: h)) ⟨b, hb, b', child, bad'⟩
        fun h c' S' short sel' => forced (c :: h) c' S' (by simpa using short) sel')
    obtain ⟨S', sel', none⟩ := clean
    refine ⟨S', sel', ?_⟩
    have : t ≠ [] := fun empty => more (List.length_eq_zero_iff.mp
      ((length_of_mem_vectors ht).symm.trans (by rw [empty]; rfl)))
    rwa [List.dropLast_cons_of_ne_nil this] at none

section Core
variable {A R : Type} {n : B → Nat}

/-- Core's `SamplingDesign` as a design of two stages: the first challenge selects parents and the
    second their children. -/
def ofCore (s : SPOT.SamplingDesign A R n) : Design (A ⊕ R) (B ⊕ SPOT.Partition.Child n) where
  selected
    | [] => some []
    | [.inl a] => some ((s.stageOne a).map .inl)
    | [.inl a, .inr r] => (s.stageTwo a r).map (·.map .inr)
    | _ => none

/-- A child of Core's partition and its parent. -/
def coreKid : B ⊕ SPOT.Partition.Child n → B ⊕ SPOT.Partition.Child n → Prop
  | .inl b, .inr j => j.fst = b
  | _, _ => False

open Classical in
/-- Core's `Coverage` is `Coverage` of its design at the two stages, as a count. -/
theorem coverage_core {s : SPOT.SamplingDesign A R n} {first : List A} {second : List R}
    {harmful : (B → Bool) → Prop} {ε : ErrorRate}
    (coverage : Security.Coverage s first second harmful ε) :
    Coverage (ofCore s) coreKid [first.map .inl, second.map .inr]
      (fun bad => harmful fun b => decide (bad (.inl b)))
      (ε.allowance (first.flatMap fun a => second.map (Prod.mk a)).length) := by
  intro bad harm forced
  refine Nat.le_trans (Nat.le_of_eq ?_) (coverage.2.2 _ harm (fun a b k => bad [.inl a] (.inr ⟨b, k⟩))
    fun a _ b hb isBad => ?_)
  · rw [hits_vectors, List.map_map, hits.rows]
    refine congrArg List.sum (List.map_congr_left fun a _ => ?_)
    rw [Function.comp_apply, hits_single, hits_map]
    refine hits_congr _ fun r _ => ?_
    simp only [Clean, ofCore, Security.Selected]
    cases s.stageTwo a r <;> simp
  · obtain ⟨b', child, bad'⟩ := forced [] (.inl a) _ (by simp) rfl (.inl b)
      (List.mem_map_of_mem hb) (of_decide_eq_true isBad)
    match b', child with
    | .inr ⟨_, k⟩, rfl => exact ⟨k, bad'⟩

end Core
end Constructions.Spot
