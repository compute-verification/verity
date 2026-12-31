module

/-! Natural-number sums over finite lists. Each occurrence contributes once,
    even when several entries are equal. -/

@[expose] public section
set_option autoImplicit false
namespace List
variable {α : Type _} {β : Type _}

def sumBy (xs : List α) (f : α → Nat) := (xs.map f).sum

theorem sumBy_add (xs : List α) (f g : α → Nat) :
    xs.sumBy (fun x => f x + g x) = xs.sumBy f + xs.sumBy g := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    simp only [sumBy, map_cons, sum_cons] at ih ⊢
    omega

theorem sumBy_mul (xs : List α) (k : Nat) (f : α → Nat) :
    xs.sumBy (fun x => k * f x) = k * xs.sumBy f := by
  induction xs with
  | nil => simp [sumBy]
  | cons x xs ih =>
    simp only [sumBy, map_cons, sum_cons, Nat.mul_add] at ih ⊢
    rw [ih]

theorem sumBy_congr {xs : List α} {f g : α → Nat} (h : ∀ x ∈ xs, f x = g x) :
    xs.sumBy f = xs.sumBy g :=
  congrArg List.sum (map_congr_left h)

theorem sumBy_mono (xs : List α) (f g : α → Nat) (h : ∀ x ∈ xs, f x ≤ g x) :
    xs.sumBy f ≤ xs.sumBy g := by
  induction xs with
  | nil => exact Nat.le_refl _
  | cons x xs ih =>
    exact Nat.add_le_add (h _ (mem_cons_self ..)) (ih fun y m => h _ (mem_cons_of_mem _ m))

theorem sumBy_const (xs : List α) (k : Nat) :
    xs.sumBy (fun _ => k) = xs.length * k := by
  simp [sumBy, map_const', sum_replicate_nat]

theorem sumBy_comm (xs : List α) (ys : List β) (f : α → β → Nat) :
    xs.sumBy (fun x => ys.sumBy (f x)) = ys.sumBy (fun y => xs.sumBy (fun x => f x y)) := by
  induction xs with
  | nil => simp [sumBy, map_const', sum_replicate_nat]
  | cons x xs ih =>
    change ys.sumBy (f x) + xs.sumBy (fun x => ys.sumBy (f x)) =
      ys.sumBy (fun y => f x y + xs.sumBy (fun i => f i y))
    rw [sumBy_add, ih]

theorem sumBy_map (xs : List α) (g : α → β) (f : β → Nat) :
    (xs.map g).sumBy f = xs.sumBy (fun x => f (g x)) := by
  simp only [sumBy, map_map, Function.comp_def]

theorem sumBy_flatMap (xs : List α) (g : α → List β) (f : β → Nat) :
    (xs.flatMap g).sumBy f = xs.sumBy (fun x => (g x).sumBy f) := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    simp only [sumBy, flatMap_cons, map_append, sum_append, map_cons, sum_cons] at ih ⊢
    rw [ih]

theorem sumBy_indicator (xs : List α) (p : α → Bool) :
    xs.sumBy (fun x => if p x then 1 else 0) = xs.countP p := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    simp only [sumBy, map_cons, sum_cons, countP_cons] at ih ⊢
    omega

end List
