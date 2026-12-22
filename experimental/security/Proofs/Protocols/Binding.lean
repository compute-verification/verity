import security.Proofs.Finite

/-! Fixing a reference from the runs themselves. Each run may exhibit a
    value for one commitment. Two runs exhibiting different values are a
    collision, found by running the experiment twice. `mode` is a
    reference that few runs depart from: the square of their number is at
    most the number of colliding pairs. -/
set_option autoImplicit false
namespace Verity.Security
variable {R X : Type}

/-- The run exhibits a value other than the reference. -/
def departs (value : R → Option X) (reference : Option X) (r : R) : Prop :=
  ∃ x, value r = some x ∧ some x ≠ reference

/-- The two runs exhibit different values. -/
def collide (value : R → Option X) (pair : R × R) : Prop :=
  ∃ x y, value pair.1 = some x ∧ value pair.2 = some y ∧ x ≠ y

/-- All ordered pairs of runs: the experiment run twice, independently. -/
def twice (runs : List R) : List (R × R) := runs.flatMap fun r => runs.map (Prod.mk r)

private theorem least (runs : List R) (d : R → Nat) (ok : R → Prop) (n : Nat) :
    (∃ r ∈ runs, ok r ∧ d r ≤ n) → ∃ r ∈ runs, ok r ∧ ∀ s ∈ runs, ok s → d r ≤ d s := by
  induction n with
  | zero =>
    rintro ⟨r, mem, good, zero⟩
    exact ⟨r, mem, good, fun s _ _ => by omega⟩
  | succ n ih =>
    rintro ⟨r, mem, good, bound⟩
    by_cases lower : ∃ s ∈ runs, ok s ∧ d s ≤ n
    · exact ih lower
    · refine ⟨r, mem, good, fun s hs gs => ?_⟩
      have : ¬d s ≤ n := fun le => lower ⟨s, hs, gs, le⟩
      omega

private theorem pairs (value : R → Option X) (runs outer : List R) (m : Nat)
    (each : ∀ r ∈ outer, (value r).isSome → m ≤ hits runs (departs value (value r))) :
    hits outer (fun r => (value r).isSome) * m ≤
      hits (outer.flatMap fun r => runs.map (Prod.mk r)) (collide value) := by
  induction outer with
  | nil => simp [hits]
  | cons r rest ih =>
    have tail := ih fun s hs => each s (List.mem_cons_of_mem _ hs)
    have row : hits (runs.map (Prod.mk r)) (collide value) = hits runs fun s => collide value (r, s) := by
      unfold hits
      rw [List.countP_map]
      rfl
    have split : hits ((r :: rest).flatMap fun r => runs.map (Prod.mk r)) (collide value) =
        hits runs (fun s => collide value (r, s)) +
          hits (rest.flatMap fun r => runs.map (Prod.mk r)) (collide value) := by
      rw [← row]
      unfold hits
      rw [List.flatMap_cons, List.countP_append]
    rw [split]
    cases shown : value r with
    | none =>
      have same : hits (r :: rest) (fun r => (value r).isSome) = hits rest fun r => (value r).isSome := by
        simp [hits, shown]
      rw [same]
      exact Nat.le_trans tail (Nat.le_add_left _ _)
    | some x =>
      have more : hits (r :: rest) (fun r => (value r).isSome) =
          hits rest (fun r => (value r).isSome) + 1 := by
        simp [hits, shown]
      have head : m ≤ hits runs fun s => collide value (r, s) :=
        Nat.le_trans (each r List.mem_cons_self (by simp [shown]))
          (hits.mono runs (a := departs value (value r)) fun s h => by
            obtain ⟨y, hy, differ⟩ := h
            exact ⟨x, y, shown, hy, fun same => differ (by rw [shown, same])⟩)
      rw [more, Nat.add_mul, Nat.one_mul, Nat.add_comm]
      exact Nat.add_le_add head tail

open Classical in
/-- The reference the runs fix for one commitment: a value some run
    exhibits that the fewest runs depart from, and none when no run
    exhibits a value. It reads no challenge. -/
noncomputable def mode (value : R → Option X) (runs : List R) : Option X :=
  if h : ∃ r ∈ runs, (value r).isSome ∧ ∀ s ∈ runs, (value s).isSome →
      hits runs (departs value (value r)) ≤ hits runs (departs value (value s))
  then value h.choose else none

theorem mode_mem {value : R → Option X} {runs : List R} {x : X} (h : mode value runs = some x) :
    ∃ r ∈ runs, value r = some x := by
  unfold mode at h
  split at h
  · next c => exact ⟨c.choose, c.choose_spec.1, h⟩
  · cases h

theorem mode_isSome {value : R → Option X} {runs : List R} (any : ∃ r ∈ runs, (value r).isSome) :
    (mode value runs).isSome := by
  obtain ⟨r, mem, shown⟩ := any
  have c := least runs (fun r => hits runs (departs value (value r))) (fun r => (value r).isSome) _
    ⟨r, mem, shown, Nat.le_refl _⟩
  unfold mode
  rw [dite_eq_left c]
  exact c.choose_spec.2.1

/-- Few runs depart from the reference: the square of their number is at
    most the number of colliding ordered pairs of runs. -/
theorem mode_departs (value : R → Option X) (runs : List R) :
    hits runs (departs value (mode value runs)) * hits runs (departs value (mode value runs)) ≤
      hits (twice runs) (collide value) := by
  by_cases any : ∃ r ∈ runs, (value r).isSome
  · obtain ⟨r, mem, shown⟩ := any
    have c := least runs (fun r => hits runs (departs value (value r))) (fun r => (value r).isSome) _
      ⟨r, mem, shown, Nat.le_refl _⟩
    unfold mode
    rw [dite_eq_left c]
    refine Nat.le_trans (Nat.mul_le_mul_right _ (hits.mono runs ?_))
      (pairs value runs runs _ fun s hs gs => c.choose_spec.2.2 s hs gs)
    rintro s ⟨x, hx, _⟩
    simp [hx]
  · have zero : hits runs (departs value (mode value runs)) = 0 := by
      unfold hits
      refine List.countP_eq_zero.mpr fun r mem => ?_
      simp only [decide_eq_true_eq]
      rintro ⟨x, hx, _⟩
      exact any ⟨r, mem, by simp [hx]⟩
    simp [zero]

end Verity.Security
