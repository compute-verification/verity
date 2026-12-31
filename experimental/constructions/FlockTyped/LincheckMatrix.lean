module

public import constructions.FlockTyped.LincheckSession

/-! Compile the public sparse rows into additions. At runtime the point
weights and batching challenges are field inputs. Preserve the order and
multiplicity of column indices, including repeated writes to the pin. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Linear
open Verity.Circuit Arithmetic
open Shape (axis)
open scoped Program

variable {E : Type} [Zero E] [Add E] [Mul E] {k : Nat} {I : Shape}

def select (j : I.Pos) : Circuit I Scalar := .ret (.ofFn fun _ => j)

def bump (w : Circuit I Scalar) (p : Circuit I (axis k)) (j : Fin k) :
    Circuit I (axis k) :=
  program x do
    let v ← p x
    let a ← select (I := axis k) j v
    let b ← w x
    let c ← add (a,b)
    let out ← (.ret (Wiring.update (I := axis k) j) :
      Circuit ((axis k).sum Scalar) (axis k)) (v,c)
    return out

def vectorOf (x : I.Pos → E) (p : Circuit I (axis k)) : Vector E k :=
  Vector.ofFn (run p x)

def put (w : E) (v : Vector E k) (i : Fin k) := v.set i.val (v[i.val] + w)

theorem bump_eq (x : I.Pos → E) (w : Circuit I Scalar) (p : Circuit I (axis k)) (j : Fin k) :
    put (run w x 0) (vectorOf x p) j = vectorOf x (bump w p j) := by
  apply Vector.ext
  intro i hi
  simp only [put,vectorOf,Vector.getElem_set,Vector.getElem_ofFn,bump,select,run,
    Program.run_let, Program.run_ret, Program.feed]
  simp -index [← run.eq_def, Fin.ext_iff]
  split <;> simp_all -index [runAdd, Wiring.get_left_eq, Wiring.get_right_eq, Wiring.get_id_eq, assoc] <;> rfl

abbrev BatchInputs (k : Nat) := Pair.sum (axis k)

def weighted (i : Fin k) : Circuit (BatchInputs k) Scalar :=
  program (mix,weights) do
    let α ← select (I := Pair) (.inl 0) mix
    let w ← select (I := axis k) i weights
    let y ← mul (w,α)
    return y

def blank (k : Nat) : Circuit (BatchInputs k) (axis k) :=
  zero _ ≫ .ret (.ofFn fun _ => 0)

def insertRow (A B : Fin k → List (Fin k)) (p : Circuit (BatchInputs k) (axis k))
    (i : Fin k) : Circuit (BatchInputs k) (axis k) :=
  (B i).foldl (bump (select (.inr i))) ((A i).foldl (bump (weighted i)) p)

def scatter (A B : Fin k → List (Fin k)) (pin : Fin k) : Circuit (BatchInputs k) (axis k) :=
  bump (select (.inl (.inr 0))) (Fin.foldl k (insertRow A B) (blank k)) pin

theorem weighted_eq (i : Fin k) (w : Fin k → E) (α β : E) :
    run (weighted i) (Sum.elim (pair α β) w) 0 = w i * α := by
  simp only [weighted, select, run, Program.run_let, Program.run_ret, Program.feed]
  simp -index [← run.eq_def, runMul, pair, scalar]

theorem scatter_eq (A B : Fin k → List (Fin k)) (pin : Fin k) (w : Fin k → E) (α β : E) :
    vectorOf (Sum.elim (pair α β) w) (scatter A B pin) =
      put β (Fin.foldl k (fun v i => (B i).foldl (put (w i))
        ((A i).foldl (put (w i * α)) v)) (Vector.replicate _ 0)) pin := by
  let x := Sum.elim (pair α β) w
  have h : vectorOf (I := BatchInputs k) x (blank k) = Vector.replicate _ 0 := by
    apply Vector.ext
    intro i hi
    simp only [vectorOf, blank, run, Program.run_seq, Program.run_ret, Program.feed,
      Vector.getElem_ofFn,Vector.getElem_replicate]
    exact runZero (I := BatchInputs k) x _
  rw [scatter, ← bump_eq, Fin.foldl_eq_finRange_foldl, Fin.foldl_eq_finRange_foldl, ← h]
  congr 1
  symm
  apply List.foldl_hom
  intro v i
  unfold insertRow
  rw [← List.foldl_hom _ (bump_eq (I := BatchInputs k) x (select (.inr i))),
    ← List.foldl_hom _ (bump_eq (I := BatchInputs k) x (weighted i))]
  unfold x
  rw [weighted_eq]
  simp [select,run,Program.run_ret,Program.feed]

section
variable [OfNat E 1]

def rowWeights (lagrange : E → Fin 64 → E) (S : Constraints) (ev : Evaluations E E S)
    : Vector E (2^S.kLog) :=
  let skip := Vector.ofFn (lagrange ev.z)
  let rows := eqTable (S.inner ev.ρ)
  Vector.ofFn fun i => skip[i.val % 64] * entryMod rows (i.val / 64)

theorem matrix_eq (lagrange : E → Fin 64 → E) (S : Constraints) (ev : Evaluations E E S) (α β : E) :
    vectorOf (Sum.elim (pair α β) (entry (rowWeights lagrange S ev))) (scatter S.rowsA S.rowsB S.pin) =
      circuitTable lagrange S ev.z ev.ρ α β := by
  rw [rowWeights,entry_ofFn]
  exact scatter_eq _ _ _ _ _ _
end
end Constructions.FlockTyped.Linear
