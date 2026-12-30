import constructions.FlockTyped.OpeningProver
import Mathlib.Algebra.CharP.Two
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.Ring

/-! The opening's numbers K = E[u]/(u² + u + x) as a commutative ring of characteristic 2, at a field E of
characteristic 2, and the sums the opening's functions take as sums of the ring. -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Finset

attribute [ext] Wide

variable {F : Type} [Field F]

theorem two_eq_zero' [CharP F 2] : (2 : F) = 0 := CharP.cast_eq_zero F 2

@[simp] theorem wide_add (a b : Wide F) : a + b = ⟨a.c0 + b.c0, a.c1 + b.c1⟩ := rfl
@[simp] theorem wide_zero : (0 : Wide F) = ⟨0, 0⟩ := rfl
@[simp] theorem wide_one : (1 : Wide F) = ⟨1, 0⟩ := rfl
@[simp] theorem wide_ofE (a : F) : Wide.ofE a = ⟨a, 0⟩ := rfl
@[simp] theorem wide_u : (Wide.u : Wide F) = ⟨0, 1⟩ := rfl
@[simp] theorem wide_smul (a : Wide F) (s : F) : a * s = ⟨a.c0 * s, a.c1 * s⟩ := rfl

instance instNegWide : Neg (Wide F) := ⟨fun a => ⟨-a.c0, -a.c1⟩⟩
instance instSubWide : Sub (Wide F) := ⟨fun a b => ⟨a.c0 - b.c0, a.c1 - b.c1⟩⟩
@[simp] theorem wide_neg (a : Wide F) : -a = ⟨-a.c0, -a.c1⟩ := rfl
@[simp] theorem wide_sub (a b : Wide F) : a - b = ⟨a.c0 - b.c0, a.c1 - b.c1⟩ := rfl

section ring
variable [CharP F 2] [Extension F]

/-- The product, with characteristic 2 used: u² = u + x. -/
@[simp] theorem wide_mul (a b : Wide F) :
    a * b = ⟨a.c0 * b.c0 + a.c1 * b.c1 * (Extension.x : F), a.c0 * b.c1 + a.c1 * b.c0 + a.c1 * b.c1⟩ := by
  show Wide.times a b = _
  simp only [Wide.times, Wide.mk.injEq, true_and]
  linear_combination a.c0 * b.c0 * two_eq_zero' (F := F)

instance instCommRingWide : CommRing (Wide F) where
  add := (· + ·)
  zero := 0
  mul := (· * ·)
  one := 1
  neg := Neg.neg
  sub := Sub.sub
  nsmul := nsmulRec
  zsmul := zsmulRec
  npow := npowRec
  add_assoc a b c := show a + b + c = a + (b + c) by ext <;> simp <;> ring
  zero_add a := show 0 + a = a by ext <;> simp
  add_zero a := show a + 0 = a by ext <;> simp
  add_comm a b := show a + b = b + a by ext <;> simp <;> ring
  mul_assoc a b c := show a * b * c = a * (b * c) by ext <;> simp <;> ring
  one_mul a := show 1 * a = a by ext <;> simp
  mul_one a := show a * 1 = a by ext <;> simp
  zero_mul a := show 0 * a = 0 by ext <;> simp
  mul_zero a := show a * 0 = 0 by ext <;> simp
  left_distrib a b c := show a * (b + c) = a * b + a * c by ext <;> simp <;> ring
  right_distrib a b c := show (a + b) * c = a * c + b * c by ext <;> simp <;> ring
  mul_comm a b := show a * b = b * a by ext <;> simp <;> ring
  neg_add_cancel a := show -a + a = 0 by ext <;> simp
  sub_eq_add_neg a b := show a - b = a + -b by ext <;> simp <;> ring

theorem wide_two : (2 : Wide F) = 0 := by
  rw [← one_add_one_eq_two]
  ext <;> simp
  linear_combination two_eq_zero' (F := F)

theorem smul_ofE (a : Wide F) (s : F) : a * s = a * Wide.ofE s := by ext <;> simp

theorem ofE_mul (a b : F) : Wide.ofE (a * b) = Wide.ofE a * Wide.ofE b := by ext <;> simp

/-- E inside K. -/
def ofERing : F →+* Wide F where
  toFun := Wide.ofE
  map_one' := rfl
  map_mul' := ofE_mul
  map_zero' := rfl
  map_add' a b := by ext <;> simp

theorem ofE_sum {α : Type} (s : Finset α) (f : α → F) : Wide.ofE (∑ i ∈ s, f i) = ∑ i ∈ s, Wide.ofE (f i) :=
  map_sum ofERing f s

theorem ofE_list_sum (l : List F) : Wide.ofE l.sum = (l.map Wide.ofE).sum := map_list_sum ofERing l

/-- A number of K from its two words. -/
theorem wide_eta (a : Wide F) : a = Wide.ofE a.c0 + Wide.ofE a.c1 * Wide.u := by ext <;> simp

end ring

theorem ofE_add (a b : F) : Wide.ofE (a + b) = Wide.ofE a + Wide.ofE b := by ext <;> simp

/-! ## Sums of the opening's functions as sums of the ring -/

theorem foldl_sum {R α : Type} [AddCommMonoid R] (g : α → R) : ∀ (l : List α) (acc : R),
    l.foldl (fun acc j => acc + g j) acc = acc + (l.map g).sum
  | [], acc => by simp
  | j :: l, acc => by simp [foldl_sum g l, add_assoc]

theorem range_sum {R : Type} [AddCommMonoid R] (f : ℕ → R) (N : ℕ) :
    ((List.range N).map f).sum = ∑ i ∈ range N, f i := by
  induction N with
  | zero => rfl
  | succ N ih => rw [List.range_succ, List.map_append, List.sum_append, ih, Finset.sum_range_succ]; simp

theorem foldl_range {R : Type} [AddCommMonoid R] (f : ℕ → R) (N : ℕ) :
    (List.range N).foldl (fun acc j => acc + f j) 0 = ∑ i ∈ range N, f i := by
  rw [foldl_sum, range_sum, zero_add]

variable [CharP F 2] [Extension F]

theorem inner_eq (f : Front F) : f.inner = ∑ y ∈ range f.size, f.word y * f.weight y := by
  rw [Front.inner, ← foldl_range]

theorem message_eq (f : Front F) : f.message =
    (∑ i ∈ range (f.size / 2), f.word (2 * i) * f.weight (2 * i),
      ∑ i ∈ range (f.size / 2), (f.word (2 * i) + f.word (2 * i + 1)) * (f.weight (2 * i) + f.weight (2 * i + 1))) := by
  have : ∀ (l : List ℕ) (m : Said F), l.foldl (fun (m : Said F) i =>
      (m.1 + f.word (2 * i) * f.weight (2 * i),
        m.2 + (f.word (2 * i) + f.word (2 * i + 1)) * (f.weight (2 * i) + f.weight (2 * i + 1)))) m =
      (m.1 + (l.map fun i => f.word (2 * i) * f.weight (2 * i)).sum,
        m.2 + (l.map fun i => (f.word (2 * i) + f.word (2 * i + 1)) * (f.weight (2 * i) + f.weight (2 * i + 1))).sum) := by
    intro l
    induction l with
    | nil => intro m; simp
    | cons j l ih => intro m; rw [List.foldl_cons, ih]; simp [add_assoc]
  rw [Front.message, this, range_sum, range_sum]
  simp only [zero_add]

end Constructions.FlockTyped
