module

public import Proofs.Constructions.FlockTyped.MaskedCompleteness

/-! A nonempty source of challenges gives a nonempty session experiment. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Common

private theorem bind_ne_nil {α β : Type} {xs : List α} {f : α → List β}
    (h : xs ≠ []) (k : ∀ x, f x ≠ []) : xs.flatMap f ≠ [] := by
  obtain ⟨x, mem⟩ := List.exists_mem_of_ne_nil xs h
  exact fun eq => k x (List.flatMap_eq_nil_iff.mp eq x mem)

private theorem vectors_ne_nil {α : Type} (xs : List (List α)) (h : ∀ x ∈ xs, x ≠ []) :
    vectors xs ≠ [] := by
  induction xs with
  | nil => simp [vectors]
  | cons x xs ih =>
    exact bind_ne_nil (h x (by simp)) fun _ =>
      mt List.map_eq_nil_iff.mp (ih fun y hy => h y (by simp [hy]))

private theorem seqs_ne_nil {α : Type} {xs : List α} (h : xs ≠ []) (n : Nat) : seqs xs n ≠ [] := by
  rw [← List.length_pos_iff, length_seqs]
  exact Nat.pow_pos (List.length_pos_iff.mpr h)

private theorem draws_ne_nil {α : Type} {xs : List α} (h : xs ≠ []) (n : Nat) : draws xs n ≠ [] := by
  rw [← List.length_pos_iff, length_draws]
  exact Nat.pow_pos (List.length_pos_iff.mpr h)

variable {F : Type} {xs : List F}

private theorem wide_ne_nil (h : xs ≠ []) : wides xs ≠ [] := by
  unfold wides Transfer.pairs
  exact mt List.map_eq_nil_iff.mp (bind_ne_nil h fun _ => mt List.map_eq_nil_iff.mp h)

theorem repetition_ne_nil (h : xs ≠ []) (sch : List Level) (S : Constraints) :
    everyRepetition xs sch S ≠ [] := by
  have wide := wide_ne_nil h
  have query (lv : Level) : everyQuery xs lv ≠ [] :=
    bind_ne_nil (seqs_ne_nil h _) fun _ => bind_ne_nil (seqs_ne_nil h _) fun _ =>
      mt List.map_eq_nil_iff.mp h
  have fold (lv next : Level) : everyFold xs lv next ≠ [] := by
    unfold everyFold
    refine bind_ne_nil (seqs_ne_nil wide _) fun _ => bind_ne_nil (seqs_ne_nil ?_ _) fun _ => ?_
    · exact bind_ne_nil (seqs_ne_nil h _) fun _ => mt List.map_eq_nil_iff.mp h
    · exact mt List.map_eq_nil_iff.mp (query lv)
  have op : everyOpening xs sch S ≠ [] := by
    unfold everyOpening
    refine bind_ne_nil (seqs_ne_nil h _) fun _ => bind_ne_nil h fun _ =>
      bind_ne_nil (vectors_ne_nil _ ?_) fun _ => bind_ne_nil (seqs_ne_nil wide _) fun _ =>
        mt List.map_eq_nil_iff.mp (query _)
    intro x hx
    obtain ⟨_, _, rfl⟩ := List.mem_map.mp hx
    exact fold _ _
  unfold everyRepetition zerocheckDraws laterDraws lincheckDraws ringSwitchDraws
  repeat' first
    | exact h
    | exact op
    | apply draws_ne_nil
    | apply mt List.map_eq_nil_iff.mp
    | refine bind_ne_nil ?_ fun _ => ?_

theorem inner_ne_nil (h : xs ≠ []) : everyInner xs ≠ [] := by
  unfold everyInner
  exact bind_ne_nil h fun _ => bind_ne_nil (seqs_ne_nil h _) fun _ =>
    bind_ne_nil h fun _ => mt List.map_eq_nil_iff.mp (seqs_ne_nil h _)

theorem masked_session_ne_nil (h : xs ≠ []) (S : Constraints) :
    everyMaskedSession xs S ≠ [] := by
  have wide := wide_ne_nil h
  have rep : maskedDraws xs S ≠ [] := by
    unfold maskedDraws Transfer.pairs
    exact bind_ne_nil (repetition_ne_nil h _ _) fun _ =>
      bind_ne_nil (bind_ne_nil wide fun _ => mt List.map_eq_nil_iff.mp wide) fun _ =>
        mt List.map_eq_nil_iff.mp (inner_ne_nil h)
  unfold everyMaskedSession
  exact bind_ne_nil (draws_ne_nil (draws_ne_nil h _) _) fun _ =>
    bind_ne_nil rep fun _ => mt List.map_eq_nil_iff.mp rep

end Constructions.FlockTyped
