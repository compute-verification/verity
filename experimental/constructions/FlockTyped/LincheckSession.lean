module

public import constructions.FlockTyped.LincheckProduct

/-! Lincheck from the two batching challenges through the final row.
The prover prepares its tables only after receiving α and β. The verifier
supplies its own folded coefficients. Each party evaluates the same skip
circuit locally, so the last challenge crosses the boundary just once. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Linear
open Verity.Circuit Arithmetic
open Shape (axis)
open scoped Program

abbrev Reading := Scalar.sum Row
abbrev Final := Reading.sum (Reading.sum Pair)
abbrev Challenges (n : Nat) := Pair.sum ((axis n).sum Scalar)
abbrev Start (P K : Shape) (n : Nat) := (P.sum K).sum (K.sum (Pair.sum (Row.sum (Challenges n))))

variable {K : Shape}

def readAt (skip : Circuit (Scalar.sum K) Row) : Circuit (Row.sum (Scalar.sum K)) Reading :=
  program (row,last,constants) do
    let weights ← skip (last,constants)
    let value ← product 64 (row,weights)
    return (value,weights)

def finish (skip : Circuit (Scalar.sum K) Row) : Circuit (Row.sum (Row.sum (Scalar.sum K))) (Reading.sum Pair) :=
  program (row,coeff,last,constants) do
    let lhs ← product 64 (row,coeff)
    let next ← readAt skip (row,last,constants)
    return (next,lhs,last)

variable {P : Shape} (n : Nat) (prepare : Circuit (Pair.sum P) (Tables (width n)))
  (skip : Circuit (Scalar.sum K) Row)

/-- Each party has its own copy of the public interpolation constants.
The remaining verifier inputs are the previous evaluations a,b,
the independent folded coefficients, α,β, the round challenges and last.
The two parties retain their readings. Only the verifier gets the equation. -/
def lincheckProgram : Circuit (Start P K n) Final :=
  program (localData,kv,claims,coeff,mix,challenges,last) do
    let (data,kp) ← wires (P.sum K) localData
    let tables ← Program.annotate prover prepare (mix,data)
    let claim ← Program.annotate verifier initial (claims,mix)
    let (folded,rhs) ← rounds n (tables,claim,challenges)
    let (unused,row) ← wires (Tables 64) folded
    let (v,lhs,issued) ← Program.annotate verifier (finish skip) (row,coeff,last,kv)
    let p ← Program.annotate prover (readAt skip) (row,issued,kp)
    return (p,v,lhs,rhs)

def sessionSource : (Start P K n).Pos → Nat :=
  owners (A := P.sum K) (B := K.sum (Pair.sum (Row.sum (Challenges n))))
def sessionTarget : Final.Pos → Nat :=
  owners (A := Reading) (B := Reading.sum Pair)

theorem session_readBack :
    Program.deserialize (lincheckProgram n prepare skip).serialize =
      some (lincheckProgram n prepare skip) := Program.deserialize_serialize _

variable {E : Type} [Zero E] [Add E] [Mul E]

variable (constants : K.Pos → E)

def sessionInput (data : P.Pos → E) (a b : E) (coeff : Nat → E) (α β : E)
    (r : Fin n → E) (last : E) : (Start P K n).Pos → E :=
  Sum.elim (Sum.elim data constants) (Sum.elim constants (Sum.elim (pair a b) (Sum.elim (fun i => coeff i.val)
    (Sum.elim (pair α β) (Sum.elim r (scalar last))))))

def reading (row : Fin 64 → E) (weights : Nat → E) : Reading.Pos → E :=
  Sum.elim (scalar (dot row weights)) (fun i => weights i.val)

theorem readAt_eq (row : Fin 64 → E) (last : E) (w : Nat → E)
    (hw : run skip (Sum.elim (scalar last) constants) = fun i => w i.val) :
    run (readAt skip) (Sum.elim row (Sum.elim (scalar last) constants)) = reading row w := by
  simp only [readAt, run, Program.run_let, Program.run_ret, Program.feed]
  simp -index only [← run.eq_def, Wiring.get_append, Wiring.get_left_eq, Wiring.get_right_eq, Wiring.get_id_eq,
    Function.comp_id, assoc, Sum.comp_elim, Sum.elim_comp_inl, Sum.elim_comp_inr, hw]
  erw [readRow row w]
  rfl

theorem finish_eq (row : Fin 64 → E) (coeff : Nat → E) (last : E) (w : Nat → E)
    (hw : run skip (Sum.elim (scalar last) constants) = fun i => w i.val) :
    run (finish skip) (Sum.elim row (Sum.elim (fun i => coeff i.val) (Sum.elim (scalar last) constants))) =
      Sum.elim (reading row w) (pair (dot row coeff) last) := by
  simp only [finish, run, Program.run_let, Program.run_ret, Program.feed]
  simp -index only [← run.eq_def, Wiring.get_append, Wiring.get_left_eq, Wiring.get_right_eq, Wiring.get_id_eq,
    Function.comp_id, assoc, Sum.comp_elim, Sum.elim_comp_inl, Sum.elim_comp_inr]
  erw [readRow row coeff,readAt_eq skip constants row last w hw]
  rfl

private theorem join (row : Fin 64 → E) (coeff : Nat → E) (last rhs : E) (w : Nat → E)
    (v : (Reading.sum Pair).Pos → E)
    (hv : v = Sum.elim (reading row w) (pair (dot row coeff) last))
    (hw : run skip (Sum.elim (scalar last) constants) = fun i => w i.val) :
    Sum.elim (run (readAt skip) (Sum.elim row (Sum.elim (v ∘ Sum.inr ∘ Sum.inr) constants)))
      (Sum.elim (v ∘ Sum.inl) (Sum.elim (v ∘ Sum.inr ∘ Sum.inl) (scalar rhs))) =
      Sum.elim (reading row w) (Sum.elim (reading row w) (pair (dot row coeff) rhs)) := by
  subst v
  exact congrArg (fun a => Sum.elim a (Sum.elim (reading row w) (pair (dot row coeff) rhs)))
    (readAt_eq skip constants row last w hw)

theorem session_eq (data : P.Pos → E) (a b : E) (coeff : Nat → E)
    (α β : E) (r : Fin n → E) (last : E) (c z w : Nat → E)
    (hp : run prepare (Sum.elim (pair α β) data) = tables (width n) c z)
    (hw : run skip (Sum.elim (scalar last) constants) = fun i => w i.val) :
    let (messages,row) := lincheckTables r c z
    let rhs := lincheckRounds r (a * α + b + β) messages
    let next := reading row w
    run (lincheckProgram n prepare skip) (sessionInput n constants data a b coeff α β r last) =
      Sum.elim next (Sum.elim next (pair (dot row coeff) rhs)) := by
  rw [lincheckTables_eq]
  simp only [lincheckProgram, sessionInput, wires, run, Program.run_let,
    Program.run_annotate, Program.run_ret, Program.feed]
  simp -index only [← run.eq_def, Wiring.get_append, Wiring.get_left_eq, Wiring.get_right_eq, Wiring.get_id_eq,
    Function.comp_id, assoc, Sum.comp_elim, Sum.elim_comp_inl, Sum.elim_comp_inr, hp, initial_eq]
  erw [rounds_eq n c z (a * α + b + β) r]
  simp only [tables, Sum.elim_comp_inl, Sum.elim_comp_inr]
  let row := fun i : Fin 64 => lincheckFold n r z i.val
  exact join skip constants row coeff last _ w _ (finish_eq skip constants row coeff last w hw) hw
end Constructions.FlockTyped.Linear
