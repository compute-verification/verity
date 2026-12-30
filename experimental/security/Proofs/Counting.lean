module

public import security.Proofs.Finite

/-! Counts over lists of runs, beside `Proofs/Finite.lean`: sums, pairs of
    runs counted by either component, and Cauchy–Schwarz. This package
    builds without Mathlib, so `sum_le`, `sum_add` and `sum_const` are
    proved here although Mathlib has them. -/

@[expose] public section
set_option autoImplicit false
namespace Verity
variable {A C I R : Type}

theorem sum_le (l : List I) {f g : I → Nat} (le : ∀ i ∈ l, f i ≤ g i) : (l.map f).sum ≤ (l.map g).sum := by
  induction l with
  | nil => simp
  | cons i is ih =>
    simp only [List.map_cons, List.sum_cons]
    exact Nat.add_le_add (le i List.mem_cons_self) (ih fun k hk => le k (List.mem_cons_of_mem _ hk))

theorem sum_add (l : List I) (f g : I → Nat) : (l.map fun i => f i + g i).sum = (l.map f).sum + (l.map g).sum := by
  induction l with
  | nil => rfl
  | cons i is ih => simp only [List.map_cons, List.sum_cons, ih]; omega

theorem sum_const (l : List I) (c : Nat) : (l.map fun _ => c).sum = l.length * c := by
  induction l with
  | nil => simp
  | cons i is ih => simp only [List.map_cons, List.sum_cons, List.length_cons, ih, Nat.succ_mul]; omega

theorem sum_zero (l : List I) (f : I → Nat) (h : ∀ i ∈ l, f i = 0) : (l.map f).sum = 0 := by
  rw [List.map_congr_left h, sum_const]
  exact Nat.mul_zero _

private theorem two_mul_le (a b : Nat) : 2 * (a * b) ≤ a * a + b * b := by
  rcases Nat.le_total a b with h | h
  · obtain ⟨c, rfl⟩ := Nat.exists_eq_add_of_le h
    simp only [Nat.mul_add, Nat.add_mul]
    have : c * a = a * c := Nat.mul_comm _ _
    omega
  · obtain ⟨c, rfl⟩ := Nat.exists_eq_add_of_le h
    simp only [Nat.mul_add, Nat.add_mul]
    have : c * b = b * c := Nat.mul_comm _ _
    omega

/-- Cauchy–Schwarz over a list, as a product of counts. -/
theorem sum_mul_sum_le (l : List I) (f : I → Nat) :
    (l.map f).sum * (l.map f).sum ≤ l.length * (l.map fun i => f i * f i).sum := by
  induction l with
  | nil => simp
  | cons i is ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons]
    have cross : 2 * (f i * (is.map f).sum) ≤
        is.length * (f i * f i) + (is.map fun i => f i * f i).sum := by
      clear ih
      induction is with
      | nil => simp
      | cons k ks ih =>
        simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.mul_add, Nat.add_mul, Nat.one_mul]
        have := two_mul_le (f i) (f k)
        omega
    simp only [Nat.add_mul, Nat.mul_add, Nat.one_mul]
    have : (is.map f).sum * f i = f i * (is.map f).sum := Nat.mul_comm _ _
    omega

/-- Among the runs that satisfy `ok`, one minimizes d. -/
theorem least (runs : List R) (d : R → Nat) (ok : R → Prop) (n : Nat) :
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

namespace hits

/-- `hits.mono` for an implication that holds on the listed runs only. -/
theorem mono_mem (runs : List R) {a c : R → Prop} (sub : ∀ w ∈ runs, a w → c w) : hits runs a ≤ hits runs c := by
  apply List.countP_mono_left
  simpa only [decide_eq_true_eq] using sub

theorem zero (runs : List R) {event : R → Prop} (never : ∀ w ∈ runs, ¬event w) : hits runs event = 0 :=
  List.countP_eq_zero.mpr fun w mem h => never w mem (by simpa using h)

theorem all (runs : List R) {event : R → Prop} (always : ∀ w ∈ runs, event w) : hits runs event = runs.length :=
  List.countP_eq_length.mpr fun w mem => by simpa using always w mem

/-- A probability bound as a count. If the event has rate at most
    `num / den` over the listed runs, it holds on at most that share of
    them, rounded down. A bound over a finite uniform space reads so over
    any list that enumerates the space with equal multiplicity. -/
theorem of_rate (runs : List R) {event : R → Prop} {num den : Nat} (positive : 0 < den)
    (rate : hits runs event * den ≤ num * runs.length) : hits runs event ≤ num * runs.length / den :=
  (Nat.le_div_iff_mul_le positive).mpr rate

theorem flatMap (l : List I) (f : I → List R) (event : R → Prop) :
    hits (l.flatMap f) event = (l.map fun i => hits (f i) event).sum := by
  unfold hits
  rw [List.countP_flatMap]
  rfl

theorem cons (a : A) (l : List A) (event : A → Prop) : hits (a :: l) event = hits [a] event + hits l event :=
  List.countP_append (l₁ := [a])

/-- Count pairs by their first component. -/
theorem rows (l : List A) (m : List C) (event : A × C → Prop) :
    hits (l.flatMap fun a => m.map (Prod.mk a)) event = (l.map fun a => hits m fun c => event (a, c)).sum := by
  rw [flatMap]
  refine congrArg List.sum (List.map_congr_left fun a _ => ?_)
  unfold hits
  rw [List.countP_map]
  rfl

/-- Count the same pairs by their second component. -/
theorem columns (l : List A) (m : List C) (event : A × C → Prop) :
    hits (l.flatMap fun a => m.map (Prod.mk a)) event = (m.map fun c => hits l fun a => event (a, c)).sum := by
  rw [rows]
  induction l with
  | nil => simp [hits, sum_const]
  | cons a l ih =>
    have split : (m.map fun c => hits (a :: l) fun a => event (a, c)) =
        m.map fun c => hits [c] (fun c => event (a, c)) + hits l fun a => event (a, c) :=
      List.map_congr_left fun c _ => by rw [cons]; simp [hits]
    have single : hits m (fun c => event (a, c)) = (m.map fun c => hits [c] fun c => event (a, c)).sum := by
      clear split ih
      induction m with
      | nil => simp [hits]
      | cons c m ih => rw [cons, ih]; rfl
    rw [List.map_cons, List.sum_cons, ih, split, sum_add, single]

end hits
end Verity
