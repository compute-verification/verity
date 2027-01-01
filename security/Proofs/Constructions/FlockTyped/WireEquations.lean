module

public import Proofs.Constructions.FlockTyped.WireMaskedRoute

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Common.Word64 Verity.Circuit
open _root_.Flock (F128)

def equationWords {n : Nat} (first second : Bool) (x : Fin n → F128) : Fin (n+n+2) → UInt64 :=
  Fin.cons (if first then 1 else 0) (Fin.cons (if second then 1 else 0)
    (Fin.append (fun i => (x i).lo) (fun i => (x i).hi)))

theorem equationWords_eq {n : Nat} (first second : Bool) (x y : Fin n → F128) :
    equationWords first second x = equationWords true true y ↔
      first = true ∧ second = true ∧ x = y := by
  constructor
  · intro h
    have a := congrFun h 0
    have b := congrFun h (Fin.succ 0)
    refine ⟨by cases first <;> simp [equationWords] at a ⊢,
      by cases second <;> simp [equationWords] at b ⊢, ?_⟩
    funext i
    have l := congrFun h (Fin.castAdd n i).succ.succ
    have r := congrFun h (Fin.natAdd n i).succ.succ
    simp only [equationWords, Fin.cons_succ, Fin.append_left, Fin.append_right] at l r
    exact congrArg₂ F128.mk l r
  · rintro ⟨rfl,rfl,rfl⟩
    rfl

def checkEquations (first second : Bool) (es : List (Equation F128)) : Bool :=
  let n := es.length + es.length + 2
  let x := equationWords first second fun i => (es.get i).1
  let y := equationWords true true fun i => (es.get i).2
  match Program.deserialize (I := (Shape.axis n).sum (Shape.axis n)) (O := Limb)
      (Op := Gate) (equal n).serialize with
  | some q => Program.evaluate (@Common.Word64.eval) (· != 0) q (Sum.elim x y) 0 != 0
  | none => false

theorem checkEquations_eq (first second : Bool) (es : List (Equation F128)) :
    checkEquations first second es = sessionDecision first second es := by
  simp only [checkEquations, Program.deserialize_serialize, ← Program.run_eq_evaluate]
  have eq := equal_eq
  unfold Common.Word64.run at eq
  erw [eq]
  apply Bool.eq_iff_iff.mpr
  split <;> rename_i h <;> rw [equationWords_eq] at h <;>
    simpa [funext_iff, sessionDecision, List.all_eq_true, List.mem_iff_get, and_assoc] using h

end Constructions.FlockTyped.Deployed
