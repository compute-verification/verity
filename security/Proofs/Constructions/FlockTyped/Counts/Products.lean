module

public import Proofs.Constructions.FlockTyped.Counts.Blocks
public import Mathlib.Data.List.Perm.Basic

/-! Regrouping and exchanging independent draws. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Common

theorem vectors_append {A : Type} (xs ys : List (List A)) :
    vectors (xs ++ ys) = (vectors xs).flatMap fun a => (vectors ys).map (a ++ ·) := by
  induction xs with
  | nil => simp [vectors]
  | cons x xs ih =>
    simp only [List.cons_append, vectors, ih, List.map_flatMap, List.map_map,
      List.flatMap_assoc, List.flatMap_map, Function.comp_def]

variable {C : Type}

theorem flatMap_cons_perm {B : Type} (hd : B → C) (tl : B → List C) : ∀ ys : List B,
    (ys.flatMap fun b => hd b :: tl b).Perm (ys.map hd ++ ys.flatMap tl)
  | [] => by simp
  | b :: ys => by
    simp only [List.flatMap_cons, List.map_cons, List.cons_append]
    refine List.Perm.cons _ (((flatMap_cons_perm hd tl ys).append_left _).trans ?_)
    exact List.perm_append_comm_assoc _ _ _

/-- Every pair of two lists, in either order. -/
theorem flatMap_map_swap {A B : Type} (f : A → B → C) : ∀ (xs : List A) (ys : List B),
    (xs.flatMap fun a => ys.map (f a)).Perm (ys.flatMap fun b => xs.map (f · b))
  | [], ys => by simp
  | a :: xs, ys => by
    rw [List.flatMap_cons]
    refine ((flatMap_map_swap f xs ys).append_left _).trans ?_
    simp only [List.map_cons]
    exact (flatMap_cons_perm (fun b => f a b) (fun b => xs.map (f · b)) ys).symm

theorem flatMap_exchange {A B : Type} (xs : List A) (ys : List B) (f : A → B → List C) :
    (xs.flatMap fun a => ys.flatMap (f a)).Perm (ys.flatMap fun b => xs.flatMap (f · b)) := by
  simpa only [List.flatMap_assoc, List.flatMap_map, Function.comp_def, id_eq] using
    (flatMap_map_swap f xs ys).flatMap_right id

end Constructions.FlockTyped
