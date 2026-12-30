import constructions.FlockTyped.Masked
import constructions.FlockTyped.OpeningHidden

/-! The masked opening's lane claim with a form's coefficients stored after every lane round, where `laneClaim`'s are
functions each round evaluates again (`laneClaimTables_eq`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity

/-- The form with its coefficients in a table. -/
def Affine.tabulate {E : Type} {k : Nat} (a : Affine E k) : Affine E k :=
  let table := Vector.ofFn a.coeff
  ⟨a.const, fun j => table[j]⟩

theorem Affine.tabulate_eq {E : Type} {k : Nat} (a : Affine E k) : a.tabulate = a := by
  obtain ⟨c, f⟩ := a
  simp only [Affine.tabulate, Affine.mk.injEq, true_and]
  funext j
  simp

/-- Both words with their coefficients in tables. -/
def Wide.tabulate {E : Type} {k : Nat} (v : Wide (Affine E k)) : Wide (Affine E k) := ⟨v.c0.tabulate, v.c1.tabulate⟩

theorem Wide.tabulate_eq {E : Type} {k : Nat} (v : Wide (Affine E k)) : v.tabulate = v := by
  simp only [Wide.tabulate, Affine.tabulate_eq]

section lanes
variable {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] {k : Nat} {Digest : Type}

/-- `lanes` on forms, a table after every round. -/
def lanesTables : Wide (Affine E k) × Said (Affine E k) → List (Said (Affine E k)) → List (Wide E) →
    Wide (Affine E k) × Said (Affine E k)
  | s, m :: ms, r :: rs => lanesTables ((lane s.1 s.2 r).tabulate, m) ms rs
  | s, _, _ => s

omit [OfNat E 1] [Inv E] in
theorem lanesTables_eq (s : Wide (Affine E k) × Said (Affine E k)) (ms : List (Said (Affine E k))) (rs : List (Wide E)) :
    lanesTables s ms rs = lanes s ms rs := by
  induction ms generalizing s rs with
  | nil => cases rs <;> rfl
  | cons m ms ih =>
    cases rs with
    | nil => rfl
    | cons r rs => simp only [lanesTables, lanes, Wide.tabulate_eq, ih]

/-- `laneClaim` on forms, a table after every round. -/
def laneClaimTables (T : Affine E k) (r : HiddenResponse Digest E (Affine E k)) (c : OpeningCoins E) : Wide (Affine E k) :=
  let s := lanesTables (begin T.tabulate r.value r.first c.point c.batch).claim r.lanes c.lanes0.dropLast
  (lane s.1 s.2 (c.lanes0.getLastD 0)).tabulate

omit [OfNat E 1] [Inv E] in
theorem laneClaimTables_eq (T : Affine E k) (r : HiddenResponse Digest E (Affine E k)) (c : OpeningCoins E) :
    laneClaimTables T r c = laneClaim T r c := by
  simp only [laneClaimTables, laneClaim, Affine.tabulate_eq, Wide.tabulate_eq, lanesTables_eq]

end lanes

end Constructions.FlockTyped
