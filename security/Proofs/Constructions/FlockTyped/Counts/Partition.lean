module

public import Proofs.Constructions.FlockTyped.Counts.Products

/-! Isolate a challenge in a nested enumeration without naming all the
other draws. Each function fills one block with the other draws fixed. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity

def InBlocks {C T : Type} (xs : List C) (ts : List T) (valid : (T → C) → Prop) : Prop :=
  ∃ fs : List (T → C), xs.Perm (fs.flatMap fun f => ts.map f) ∧ ∀ f ∈ fs, valid f

theorem InBlocks.perm {C T : Type} {xs ys : List C} {ts : List T} {v : (T → C) → Prop}
    (p : xs.Perm ys) (h : InBlocks ys ts v) : InBlocks xs ts v := by
  obtain ⟨fs, q, ok⟩ := h
  exact ⟨fs, p.trans q, ok⟩

namespace InBlocks
variable {A C T : Type} {xs : List C} {ts : List T} {valid : (T → C) → Prop}

theorem single {f : T → C} (ok : valid f) : InBlocks (ts.map f) ts valid :=
  ⟨[f], by simp, by simpa⟩

/-- Draws before the chosen block can be fixed one at a time. -/
theorem flatMap {as : List A} {g : A → List C}
    (blocks : ∀ a ∈ as, InBlocks (g a) ts valid) : InBlocks (as.flatMap g) ts valid := by
  induction as with
  | nil => exact ⟨[], by simp, by simp⟩
  | cons a as ih =>
    obtain ⟨fs, p, h⟩ := blocks a (by simp)
    obtain ⟨gs, q, k⟩ := ih (fun x hx => blocks x (by simp [hx]))
    exact ⟨fs ++ gs, by rw [List.flatMap_cons, List.flatMap_append]; exact p.append q,
      fun f hf => (List.mem_append.mp hf).elim (h f) (k f)⟩

theorem map {ok : (T → A) → Prop} (g : C → A) (h : InBlocks xs ts valid)
    (step : ∀ f, valid f → ok (fun t => g (f t))) : InBlocks (xs.map g) ts ok := by
  obtain ⟨fs, p, good⟩ := h
  refine ⟨fs.map (fun f t => g (f t)), ?_, ?_⟩
  · simpa only [List.map_flatMap, List.flatMap_map, List.map_map, Function.comp_def] using p.map g
  · intro f hf
    obtain ⟨u, hu, rfl⟩ := List.mem_map.mp hf
    exact step u (good _ hu)

/-- The draws after a block can be moved before it when their list
is independent of the challenge. -/
theorem swap {as : List A} {g : T → A → C}
    (blocks : ∀ a ∈ as, valid (fun t => g t a)) :
    InBlocks (ts.flatMap fun t => as.map (g t)) ts valid := by
  refine ⟨as.map (fun a t => g t a), ?_, ?_⟩
  · rw [List.flatMap_map]
    exact flatMap_map_swap g ts as
  · intro f hf
    obtain ⟨a, ha, rfl⟩ := List.mem_map.mp hf
    exact blocks a ha

/-- Add an independent continuation to an existing partition. -/
theorem right {B : Type} (ys : List B) (g : C → B → A) {ok : (T → A) → Prop}
    (h : InBlocks xs ts valid) (step : ∀ f, valid f → ∀ b ∈ ys, ok (fun t => g (f t) b)) :
    InBlocks (xs.flatMap fun c => ys.map (g c)) ts ok := by
  obtain ⟨fs, perm, good⟩ := flatMap (as := ys) (g := fun b => xs.map (g · b))
    fun b hb => map (g · b) h (fun f hf => step f hf b hb)
  exact ⟨fs, (flatMap_map_swap g xs ys).trans perm, good⟩

/-- No division or nonempty support assumption is required. -/
theorem count (h : InBlocks xs ts valid) (E : C → Prop) (b : ℕ)
    (few : ∀ f, valid f → (∀ t ∈ ts, f t ∈ xs) → hits ts (fun t => E (f t)) ≤ b) :
    hits xs E * ts.length ≤ xs.length * b := by
  obtain ⟨fs, p, good⟩ := h
  have split : Splits xs fs ts (fun f t => f t) := by
    simpa only [Splits, Transfer.pairs, List.map_flatMap, List.map_map, Function.comp_def] using p
  have len : xs.length = fs.length * ts.length :=
    p.length_eq.trans (length_flatMap_const fs _ _ fun _ => List.length_map _)
  have bound := hits_splits xs fs ts _ split E b fun f hf => few f (good _ hf) fun t ht =>
    p.mem_iff.mpr (List.mem_flatMap.mpr ⟨f, hf, List.mem_map.mpr ⟨t, ht, rfl⟩⟩)
  rw [len, Nat.mul_right_comm]
  exact Nat.mul_le_mul_right _ bound

end InBlocks
end Constructions.FlockTyped
