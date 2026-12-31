module

public import constructions.FlockTyped.LincheckMatrix

/-! The same block weights are reused at every column. Witness bits enter
as field indicators. No field laws beyond multiplication by 0 and 1 are
needed to relate this circuit to the reference conditional sum. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Linear
open Verity.Circuit Arithmetic
open Shape (axis prod batch)
open scoped Program

abbrev Columns (k b : Nat) := batch k (axis b) (axis b)

def collapse (k b : Nat) : Circuit (Columns k b) (axis k) :=
  (product b).mapWith k ≫ .ret (.ofFn fun i => (i,0))

variable {E : Type} [Zero E] [Add E] [Mul E]

theorem collapse_eq (k b : Nat) (weights : Nat → E) (cells : Nat → Nat → E) (i : Fin k) :
    run (collapse k b) (Sum.elim (fun j => weights j.val) (fun (c,j) => cells c.val j.val)) i =
      sum b (fun j => weights j * cells i.val j) := by
  unfold collapse
  erw [Arithmetic.run.eq_def]
  erw [Program.run_seq,Program.run_ret]
  unfold Program.feed
  erw [Function.comp_apply, Wiring.get_ofFn, Program.run_mapWith]
  exact congrFun (product_eq b weights (cells i.val)) 0

abbrev Data (S : Constraints) :=
  (axis (2^S.kLog)).sum (Columns (2^S.kLog) (2^S.blocksLog))

theorem dimension (S : Constraints) : width (S.kLog-6) = 2^S.kLog := by
  rw [width_eq, Nat.mul_comm, show 64 = 2^6 from rfl, ← Nat.pow_add, Nat.sub_add_cancel S.six]

def prepareTables (S : Constraints) :
    Circuit (Pair.sum (Data S)) (Tables (width (S.kLog-6))) :=
  let reshape : Circuit (axis (2^S.kLog)) (axis (width (S.kLog-6))) :=
    .ret (.ofFn (Fin.cast (dimension S)))
  program (mix,rows,columns) do
    let c ← scatter S.rowsA S.rowsB S.pin (mix,rows)
    let z ← collapse (2^S.kLog) (2^S.blocksLog) columns
    let left ← reshape c
    let right ← reshape z
    return (left,right)

variable [OfNat E 1]

def indicator (S : Constraints) (z : Table S) (c j : Nat) : E :=
  if bit z (j * 2^S.kLog + c) then 1 else 0

def dataFor (S : Constraints) (z : Table S) (rows : Vector E (2^S.kLog))
    (blocks : Vector E (2^S.blocksLog)) : (Data S).Pos → E :=
  Sum.elim (entry rows) (Sum.elim (fun j => entryMod blocks j.val)
    (fun (c,j) => indicator S z c.val j.val))

theorem prepare_eq (lagrange : E → Fin 64 → E) (S : Constraints) (ev : Evaluations E E S)
    (z : Table S) (α β : E) (mul_zero : ∀ x : E, x * 0 = 0) (mul_one : ∀ x : E, x * 1 = x) :
    run (prepareTables S) (Sum.elim (pair α β) (dataFor S z (rowWeights lagrange S ev) (eqTable (S.outer ev.ρ)))) =
      tables (width (S.kLog - 6)) (entryOr 0 (circuitTable lagrange S ev.z ev.ρ α β))
        (foldedWitness S (entryMod (eqTable (S.outer ev.ρ))) z) := by
  simp only [prepareTables, dataFor, run, Program.run_let, Program.run_ret, Program.feed]
  simp -index only [← run.eq_def, Wiring.get_append, Wiring.get_left_eq, Wiring.get_right_eq, Wiring.get_id_eq,
    Function.comp_id, assoc, Sum.comp_elim, Sum.elim_comp_inl, Sum.elim_comp_inr]
  funext i
  cases i with
  | inl i =>
    have h : i.val < 2^S.kLog := (Fin.cast (dimension S) i).isLt
    simp only [tables, Sum.elim_inl, Function.comp_apply, Wiring.get_ofFn, entryOr, dite_eq_left h,
      ← matrix_eq lagrange S ev α β, vectorOf, Vector.getElem_ofFn]
    rfl
  | inr i =>
    have h : i.val < 2^S.kLog := (Fin.cast (dimension S) i).isLt
    simp only [tables, Sum.elim_inr, Function.comp_apply, Wiring.get_ofFn, foldedWitness, ite_eq_left h]
    erw [collapse_eq _ _ _ (indicator S z)]
    apply congrArg (sum _)
    funext j
    simp only [indicator, Fin.val_cast]
    split <;> simp [mul_zero,mul_one]
end Constructions.FlockTyped.Linear
