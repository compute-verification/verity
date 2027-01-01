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

abbrev EquationPorts (n : Nat) := (Shape.axis n).sum (Shape.axis n)

def equationInput (first second : Bool) (es : List (Equation F128)) :
    (EquationPorts (es.length + es.length + 2)).Pos → UInt64 :=
  let x := equationWords first second fun i => (es.get i).1
  let y := equationWords true true fun i => (es.get i).2
  Sum.elim x y

def checkEquations (first second : Bool) (es : List (Equation F128)) : Bool :=
  Common.Word64.run (equal (es.length + es.length + 2)) (equationInput first second es) 0 != 0

theorem checkEquations_eq (first second : Bool) (es : List (Equation F128)) :
    checkEquations first second es = sessionDecision first second es := by
  dsimp only [checkEquations,equationInput]
  erw [equal_eq]
  apply Bool.eq_iff_iff.mpr
  split <;> rename_i h <;> rw [equationWords_eq] at h <;>
    simpa [funext_iff, sessionDecision, List.all_eq_true, List.mem_iff_get, and_assoc] using h

open scoped Program
variable {Shared First Second : Shape}

/-- Read the transcript once. Each opening uses its own challenge wires.
An invalid shape or failed equation stops both authentication checks. -/
def decision (n : Nat) (p : Code (Shared.sum First) Limb) (q : Code (Shared.sum Second) Limb) :
    Code ((EquationPorts n).sum (Shared.sum (First.sum Second))) Limb :=
  let left : Wiring (Shared.sum (First.sum Second)) (Shared.sum First) :=
    .append (.left _ (.id Shared)) (.right _ (.left _ (.id First)))
  let right : Wiring (Shared.sum (First.sum Second)) (Shared.sum Second) :=
    .append (.left _ (.id Shared)) (.right _ (.right _ (.id Second)))
  let equations : Code ((EquationPorts n).sum (Shared.sum (First.sum Second))) Limb :=
    .ret (.left _ (.id _)) ≫ equal n
  equations.guardThen ((Program.ret (.right _ left) ≫ p).guardThen (Program.ret (.right _ right) ≫ q))

theorem decision_eq (n : Nat) (p : Code (Shared.sum First) Limb) (q : Code (Shared.sum Second) Limb)
    (e : (EquationPorts n).Pos → UInt64) (ms : Shared.Pos → UInt64)
    (x : First.Pos → UInt64) (y : Second.Pos → UInt64) :
    (run (decision n p q) (Sum.elim e (Sum.elim ms (Sum.elim x y))) 0 != 0) =
      ((run (equal n) e 0 != 0) && (run p (Sum.elim ms x) 0 != 0) && (run q (Sum.elim ms y) 0 != 0)) := by
  unfold decision Common.Word64.run
  simp only [Program.run_guardThen (eval := @eval) (test := (· != 0)), Program.run_seq, Program.run_ret,
    Program.inputs_left, Program.inputs_right, Program.inputs_pair, Program.inputs_id,
    Sum.elim_inl, Sum.elim_inr, Bool.and_assoc]

open Rounds
variable (masked : Bool) (ms : List Message) (indices : Fin 2 → List Nat × Nat)
  (sch : List Level) (a b : OpeningCoins F128)

/-- Both modes use the same decision program. Each repetition supplies
the locations of its fold messages and its deferred reply. -/
def finishTables (first second : Bool) (es : List (Equation F128)) :=
  let left := levelChallenges sch a
  let right := levelChallenges sch b
  let check := fun (w : Fin 2) ls =>
    tableCheck (messageWidth ms) (ms.map List.length) masked ls (indices w).1 (indices w).2
  let p := decision (es.length + es.length + 2) (check 0 (queryLayout left)) (check 1 (queryLayout right))
  let x := Sum.elim (equationInput first second es)
    (Sum.elim (Common.Word64.bit ∘ Frame.transcriptBits ms) (Sum.elim (queryWords left) (queryWords right)))
  Common.Word64.run p x 0 != 0

theorem finishTables_eq (first second : Bool) (es : List (Equation F128)) :
    finishTables masked ms indices sch a b first second es =
      sessionDecision (first && checkMessages masked sch a ms (indices 0))
        (second && checkMessages masked sch b ms (indices 1)) es := by
  unfold finishTables
  rw [decision_eq]
  change (checkEquations first second es &&
    checkMessages masked sch a ms (indices 0) &&
    checkMessages masked sch b ms (indices 1)) = _
  rw [checkEquations_eq]
  unfold sessionDecision
  ac_rfl

end Constructions.FlockTyped.Deployed
