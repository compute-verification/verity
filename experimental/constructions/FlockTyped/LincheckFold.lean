module

public import constructions.FlockTyped.LincheckWitness
public import constructions.FlockTyped.Multilinear

/-! Lincheck's verifier coefficients. Columns with the same six low bits
form one dot product. The same sparse matrix program serves both parties. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Linear
open Verity.Circuit Arithmetic
open Shape (axis prod)
open scoped Program

variable (S : Constraints)

def bySkip : Circuit (Size S.kLog) (prod Row (Size (S.kLog-6))) :=
  Program.seq (.ret (Wiring.reshape _ (prod (Size (S.kLog-6)) Row) (by
    change 2^S.kLog = 2^(S.kLog-6) * 64
    rw [show 64 = 2^6 from rfl, ← Nat.pow_add, Nat.sub_add_cancel S.six])))
    (.ret (Wiring.transpose _ _))

variable {E : Type} [Zero E] [Add E] [Mul E] [OfNat E 1]

omit [OfNat E 1] in
theorem bySkip_eq (v : Vector E (2^S.kLog)) :
    run (bySkip S) (entry v) = fun (s,i) => entryOr 0 v (i.val * 64 + s.val) := by
  funext ⟨s,i⟩
  simp only [bySkip,run,Program.run_seq,Program.run_ret,Program.feed,Function.comp_apply]
  erw [Wiring.get_transpose]
  suffices ∀ h, entry v ((Wiring.reshape (Size S.kLog) (prod (Size (S.kLog-6)) Row) h).get (i,s)) =
      entryOr 0 v (i.val * 64 + s.val) from this _
  intro h
  have e := Wiring.index_reshape (Size S.kLog) (prod (Size (S.kLog-6)) Row) h (i,s)
  change ((Wiring.reshape (Size S.kLog) (prod (Size (S.kLog-6)) Row) h).get (i,s)).val = 64 * i.val + s.val at e
  rw [Nat.mul_comm] at e
  unfold entry entryOr
  rw [← e, dite_eq_left (Fin.isLt _)]
  rfl

def reduceColumns : Circuit ((Scalar.sum (axis (S.kLog-6))).sum (Size S.kLog)) Row :=
  program ((one,r),cells) do
    let weights ← equality (S.kLog-6) (one,r)
    let cols ← bySkip S cells
    let result ← collapse 64 (2^(S.kLog-6)) (weights,cols)
    return result

theorem reduceColumns_eq (r : Fin (S.kLog-6) → E) (v : Vector E (2^S.kLog)) :
    run (reduceColumns S) (Sum.elim (Sum.elim (scalar 1) r) (entry v)) =
      fun s => sum (2^(S.kLog-6)) fun u => eqAt r u * entryOr 0 v (u * 64 + s.val) := by
  unfold reduceColumns run
  refine Program.run_call (equality_eq _ r) ?_
  refine Program.run_call (bySkip_eq S v) ?_
  refine Program.run_call (X := (Size (S.kLog-6)).sum (prod Row (Size (S.kLog-6)))) (funext (collapse_eq 64 (2^(S.kLog-6)) (eqAt r)
    (fun s u => entryOr 0 v (u * 64 + s)))) ?_
  rw [Program.run_ret,Program.inputs_right,Program.inputs_id]
  rfl

abbrev WeightInputs := Row.sum (Scalar.sum (axis (S.kLog-6)))

def high (i : Fin (2^S.kLog)) : Fin (2^(S.kLog-6)) :=
  ⟨i.val / 64, by
    rw [Nat.div_lt_iff_lt_mul (by decide : 0 < 64), show 64 = 2^6 from rfl, ← Nat.pow_add,
      Nat.sub_add_cancel S.six]
    exact i.isLt⟩

def weightPairs : Circuit (Row.sum (Size (S.kLog-6))) (Tables (2^S.kLog)) :=
  .ret (.ofFn (Sum.map (fun i => ⟨i.val % 64, Nat.mod_lt _ (by decide)⟩) (high S)))

def matrixWeights : Circuit (WeightInputs S) (Size S.kLog) :=
  program (skip,one,x) do
    let rows ← equality (S.kLog-6) (one,x)
    let xy ← weightPairs S (skip,rows)
    let w ← pointwise mul (2^S.kLog) xy
    return w

theorem matrixWeights_eq (lagrange : E → Fin 64 → E) (z : E) (ρ : Fin (S.m-6) → E) :
    run (matrixWeights S) (Sum.elim (lagrange z) (Sum.elim (scalar 1) (S.inner ρ))) =
      entry (rowWeights lagrange S z ρ) := by
  let a := fun i : Fin (2^S.kLog) => lagrange z ⟨i.val % 64, Nat.mod_lt _ (by decide)⟩
  let b := fun i => eqAt (S.inner ρ) (high S i).val
  have h : run (weightPairs S) (Sum.elim (lagrange z) fun j => eqAt (S.inner ρ) j.val) =
      Sum.elim a b := by
    funext j
    rw [run,weightPairs,Program.run_ret,Program.feed,Function.comp_apply,Wiring.get_ofFn]
    cases j <;> rfl
  unfold matrixWeights run
  refine Program.run_call (equality_eq _ (S.inner ρ)) ?_
  refine Program.run_call h ?_
  refine Program.run_call (pointwise_eq mul a b) ?_
  rw [Program.run_ret,Program.inputs_right,Program.inputs_id,rowWeights,entry_ofFn]
  funext i
  simp only [Sum.elim_inr,runMul,pair,scalar,Sum.elim_inl,Vector.getElem_ofFn,entryMod_eqTable]
  rfl

abbrev FoldInputs := (WeightInputs S).sum (Pair.sum (axis (S.kLog-6)))

def foldMatrix : Circuit (FoldInputs S) Row :=
  program ((skip,one,x),mix,r) do
    let w ← matrixWeights S (skip,one,x)
    let cells ← scatter S.rowsA S.rowsB S.pin (mix,w)
    let result ← reduceColumns S ((one,r),cells)
    return result

def foldInputs (lagrange : E → Fin 64 → E) (z : E) (ρ : Fin (S.m-6) → E) (α β : E)
    (r : Fin (S.kLog-6) → E) : (FoldInputs S).Pos → E :=
  Sum.elim (Sum.elim (lagrange z) (Sum.elim (scalar 1) (S.inner ρ)))
    (Sum.elim (pair α β) (fun j => r j.rev))

theorem foldMatrix_eq (lagrange : E → Fin 64 → E) (z : E) (ρ : Fin (S.m-6) → E) (α β : E)
    (r : Fin (S.kLog-6) → E) :
    run (foldMatrix S) (foldInputs S lagrange z ρ α β r) =
      entry (foldedRow lagrange S z ρ α β r) := by
  have h := congrArg entry (matrix_eq lagrange S z ρ α β)
  rw [vectorOf,entry_ofFn] at h
  unfold foldMatrix run foldInputs
  refine Program.run_call (matrixWeights_eq S lagrange z ρ) ?_
  refine Program.run_call h ?_
  refine Program.run_call (reduceColumns_eq S (fun j => r j.rev) (circuitTable lagrange S z ρ α β)) ?_
  rw [Program.run_ret,Program.inputs_right,Program.inputs_id,foldedRow,entry_ofFn,entryMod_eqTable]
  rfl

def verifierRow (lagrange : E → Fin 64 → E) : RowFold E S :=
  fun z ρ α β r => collect (M := Id) (foldMatrix S) (foldInputs S lagrange z ρ α β r) Vector.ofFn

theorem verifierRow_eq (lagrange : E → Fin 64 → E) :
    verifierRow S lagrange = foldedRow lagrange S := by
  funext z ρ α β r
  rw [verifierRow,collect_eq,foldMatrix_eq,foldedRow,entry_ofFn]

end Constructions.FlockTyped.Linear
