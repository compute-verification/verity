import security.Definitions.Protocols.SPOT
import security.Proofs.Counting
import security.Proofs.Finite

/-! The sampling design of a sequence of stages, its coverage, and how coverage composes.

    One type of blocks serves every depth and one type of challenges every stage. The stages are the
    sequence of their sets of challenges, each a list whose repetitions are weights. -/
set_option autoImplicit false
namespace Constructions.Spot
open Verity
variable {C B : Type}

/-- The blocks selected by the challenges so far, in order. A refusal differs from an empty selection. -/
structure Design (C B : Type) where
  selected : List C → Option (List B)

/-- The design that remains once the first challenge is c. -/
def Design.after (d : Design C B) (c : C) : Design C B := ⟨fun h => d.selected (c :: h)⟩

/-- Every sequence of challenges, one from each stage's set: the experiment of the stages. -/
def runs : List (List C) → List (List C)
  | [] => [[]]
  | cs :: rest => cs.flatMap fun c => (runs rest).map (c :: ·)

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
    hits (runs coins) (Clean d bad) ≤ n

/-- Coverage against a relation of children holds against any smaller one. -/
theorem Coverage.kid_mono {d : Design C B} {kid kid' : B → B → Prop} {coins : List (List C)}
    {harmful : (B → Prop) → Prop} {n : Nat} (sub : ∀ b b', kid' b b' → kid b b')
    (coverage : Coverage d kid coins harmful n) : Coverage d kid' coins harmful n :=
  fun bad harm forced => coverage bad harm fun h c S short sel b hb isBad =>
    let ⟨b', child, wrong⟩ := forced h c S short sel b hb isBad
    ⟨b', sub b b' child, wrong⟩

theorem hits_runs (cs : List C) (rest : List (List C)) (event : List C → Prop) :
    hits (runs (cs :: rest)) event = (cs.map fun c => hits (runs rest) fun t => event (c :: t)).sum := by
  show hits (cs.flatMap fun c => (runs rest).map (c :: ·)) event = _
  rw [hits.flatMap]
  refine congrArg List.sum (List.map_congr_left fun c _ => ?_)
  unfold hits
  rw [List.countP_map]
  rfl

theorem length_of_runs {coins : List (List C)} {t : List C} (mem : t ∈ runs coins) :
    t.length = coins.length := by
  induction coins generalizing t with
  | nil => simp [runs] at mem; simp [mem]
  | cons cs rest ih =>
    obtain ⟨c, -, mem⟩ := List.mem_flatMap.mp (show t ∈ cs.flatMap fun c => (runs rest).map (c :: ·) from mem)
    obtain ⟨t, mem', rfl⟩ := List.mem_map.mp mem
    simp [ih mem']

theorem hits_single (cs : List C) (event : List C → Prop) :
    hits (runs [cs]) event = hits cs fun c => event [c] := by
  have : runs [cs] = cs.map fun c => [c] := by
    show (cs.flatMap fun c => [[]].map (c :: ·)) = _
    induction cs with
    | nil => rfl
    | cons c cs ih => rw [List.flatMap_cons, ih]; rfl
  unfold hits
  rw [this, List.countP_map]
  rfl

private theorem sum_cases (cs : List C) (first : C → Prop) (f : C → Nat) (L n : Nat)
    (yes : ∀ c ∈ cs, first c → f c ≤ L) (no : ∀ c ∈ cs, ¬first c → f c ≤ n) :
    (cs.map f).sum ≤ hits cs first * L + cs.length * n := by
  induction cs with
  | nil => simp [hits]
  | cons c cs ih =>
    have ih := ih (fun c h => yes c (List.mem_cons_of_mem _ h)) fun c h => no c (List.mem_cons_of_mem _ h)
    rw [hits.cons, List.map_cons, List.sum_cons, List.length_cons, Nat.add_mul, Nat.add_mul, Nat.one_mul]
    by_cases h : first c
    · have one : hits [c] first = 1 := by simp [hits, h]
      have := yes c List.mem_cons_self h
      rw [one, Nat.one_mul]
      omega
    · have zero : hits [c] first = 0 := by simp [hits, h]
      have := no c List.mem_cons_self h
      rw [zero, Nat.zero_mul]
      omega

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
    Coverage d kid (cs :: rest) harmful (n₁ * (runs rest).length + cs.length * n₂) := by
  intro bad harm forced
  have long : 1 < (cs :: rest).length := by
    cases rest with
    | nil => exact absurd rfl more
    | cons => simp
  have head : hits cs (fun c => Clean d bad [c]) ≤ n₁ := by
    have := first bad harm fun h c S short => absurd short (by simp)
    rwa [hits_single] at this
  rw [hits_runs]
  refine Nat.le_trans (sum_cases cs (fun c => Clean d bad [c]) _ (runs rest).length n₂
    (fun _ _ _ => List.countP_le_length) fun c mem dirty => ?_)
    (Nat.add_le_add_right (Nat.mul_le_mul_right _ head) _)
  cases sel : d.selected [c] with
  | none =>
    exact Nat.le_trans (Nat.le_of_eq (hits.zero _ fun t _ ⟨S, found, _⟩ => by
      rw [refuses c mem sel t] at found; cases found)) (Nat.zero_le _)
  | some S =>
    have ⟨b, hb, isBad⟩ : ∃ b ∈ S, bad [] b := Classical.byContradiction fun none =>
      dirty ⟨S, sel, fun b hb yes => none ⟨b, hb, yes⟩⟩
    obtain ⟨b', child, bad'⟩ := forced [] c S long sel b hb isBad
    refine Nat.le_trans (hits.mono_mem _ fun t ht clean => ?_)
      (later c mem S sel (fun h => bad (c :: h)) ⟨b, hb, b', child, bad'⟩
        fun h c' S' short sel' => forced (c :: h) c' S' (by simpa using short) sel')
    obtain ⟨S', sel', none⟩ := clean
    refine ⟨S', sel', ?_⟩
    have : t ≠ [] := fun empty => more (List.length_eq_zero_iff.mp
      ((length_of_runs ht).symm.trans (by rw [empty]; rfl)))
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

private theorem decide_congr {p q : Prop} (h : p ↔ q) :
    @decide p (Classical.propDecidable p) = true ↔ @decide q (Classical.propDecidable q) = true := by
  simp [h]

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
  · show hits ((first.map Sum.inl).flatMap fun c => (runs [second.map Sum.inr]).map (c :: ·)) _ = _
    rw [hits.flatMap, hits.rows, List.map_map]
    refine congrArg List.sum (List.map_congr_left fun a _ => ?_)
    unfold hits
    rw [Function.comp_apply, List.countP_map]
    show hits (runs [second.map Sum.inr]) _ = _
    rw [hits_single]
    unfold hits
    rw [List.countP_map]
    refine List.countP_congr fun r _ => ?_
    simp only [Function.comp_apply, Clean, ofCore, Security.Selected]
    refine decide_congr ?_
    cases s.stageTwo a r <;> simp
  · obtain ⟨b', child, bad'⟩ := forced [] (.inl a) _ (by simp) rfl (.inl b)
      (List.mem_map_of_mem hb) (of_decide_eq_true isBad)
    match b', child with
    | .inr ⟨_, k⟩, rfl => exact ⟨k, bad'⟩

end Core
end Constructions.Spot
