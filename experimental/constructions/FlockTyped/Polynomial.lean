module

public import constructions.FlockTyped.Inner
public import constructions.FlockTyped.Arithmetic

/-! Masked Flock evaluates both padded rows and their linear combination
at the same column points. The coefficients are fed highest degree first. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
namespace Polynomial
open Verity.Circuit Arithmetic
open Shape (axis prod batch)
open scoped Program

def step : Circuit (Scalar.sum Pair) Pair :=
  program (x,a,c) do
    let t ← mul (a,x)
    let y ← add (t,c)
    return (y,y)

def evaluate (n : Nat) : Circuit (Scalar.sum (prod (axis n) Scalar)) Scalar :=
  program (x,cs) do
    let z ← zero _ x
    let (y,unused) ← step.scanWith n (x,z,cs)
    return y

variable {E : Type} [Zero E] [Add E] [Mul E]

theorem step_eq (x a c : E) :
    run step (Sum.elim (fun _ => x) (Sum.elim (fun _ => a) (fun _ => c))) ∘ Sum.inl =
      fun _ => a*x+c := by
  funext i
  simp only [step,run,Program.run_let,Program.run_ret,Program.feed,Function.comp_apply]
  simp -index [← run.eq_def,runAdd,runMul]

def inputs (cs : List E) (a : E) : (batch cs.length Scalar Scalar).Pos → E :=
  Sum.elim (fun _ => a) fun (i,_) => cs.get i

theorem scan_eq (x : E) (cs : List E) (a : E) :
    run (step.scanWith cs.length) (Sum.elim (fun _ => x) (inputs cs a)) ∘ Sum.inl =
      fun _ => cs.foldl (fun v c => v*x+c) a := by
  unfold run
  rw [Program.run_scanWith]
  induction cs generalizing a with
  | nil => rfl
  | cons c cs ih =>
    let nxt := run step (Sum.elim (fun _ => x) (Sum.elim (fun _ => a) (fun _ => c))) ∘ Sum.inl
    change Verity.Dataflow.iterateM (m := Id) (n := cs.length)
      (S := Scalar.Pos) (X := Scalar.Pos) (Y := Scalar.Pos)
      (fun _ t => run step (Sum.elim (fun _ => x) t))
      (Sum.elim nxt fun (i,_) => cs.get i) ∘ Sum.inl = _
    unfold nxt
    rw [step_eq]
    exact ih _

theorem evaluate_eq (x : E) (cs : List E) :
    run (evaluate cs.reverse.length) (Sum.elim (fun _ => x) fun (i,_) => cs.reverse.get i) =
      fun _ => codeAt cs x := by
  have h := scan_eq x cs.reverse 0
  rw [List.foldl_reverse] at h
  unfold evaluate run
  erw [Program.run_let,Program.run_let,Program.run_ret,Program.inputs_right,Program.inputs_left,Program.inputs_id,Program.inputs_pair,Program.inputs_pair]
  simp only [Program.inputs_left,Program.inputs_right,Program.inputs_id,
    Sum.elim_inl,Sum.elim_inr]
  refine Eq.trans ?_ h
  unfold run inputs
  apply congrArg (fun y => (step.scanWith cs.reverse.length).run eval (fun _ => false) y ∘ Sum.inl)
  funext i
  rcases i with i | (i | ⟨i,j⟩)
  · rfl
  · exact runZero (fun _ : Scalar.Pos => x) i
  · rfl

/-- The two polynomials share each evaluation point. The coefficient
vectors are inputs to the whole map, independent of the number of points. -/
abbrev Coefficients (n : Nat) := prod (axis n) Scalar

def column (a b : Nat) : Circuit (((Coefficients a).sum (Coefficients b)).sum Scalar) Pair :=
  program ((h,μ),x) do
    let u ← evaluate a (x,h)
    let v ← evaluate b (x,μ)
    return (u,v)

def columns (a b n : Nat) := (column a b).mapWith n

def coefficients (cs : List E) : (Coefficients cs.reverse.length).Pos → E :=
  fun (i,_) => cs.reverse.get i

theorem column_eq (h μ : List E) (x : E) :
    run (column h.reverse.length μ.reverse.length)
      (Sum.elim (Sum.elim (coefficients h) (coefficients μ)) (fun _ => x)) =
    Sum.elim (fun _ => codeAt h x) (fun _ => codeAt μ x) := by
  unfold column run coefficients
  refine Program.run_call (evaluate_eq x h) ?_
  refine Program.run_call (evaluate_eq x μ) ?_
  simp only [Program.run_ret,Program.inputs_pair,Program.inputs_left,Program.inputs_right,
    Program.inputs_id,Sum.elim_inl,Sum.elim_inr]

theorem columns_eq (h μ : List E) {n : Nat} (x : Fin n → E) (i : Fin n) (j : Pair.Pos) :
    run (columns h.reverse.length μ.reverse.length n)
      (Sum.elim (Sum.elim (coefficients h) (coefficients μ)) (fun (k,_) => x k)) (i,j) =
    Sum.elim (fun _ => codeAt h (x i)) (fun _ => codeAt μ (x i)) j := by
  unfold columns run
  erw [Program.run_mapWith]
  exact congrFun (column_eq h μ (x i)) j

/-- Read the circuit outputs in point order. The list of points may be
empty and may query the same column more than once. -/
def table (h μ xs : List E) : List (E × E) :=
  let y := run (columns h.reverse.length μ.reverse.length xs.length)
    (Sum.elim (Sum.elim (coefficients h) (coefficients μ)) (fun (i,_) => xs.get i))
  List.ofFn fun i : Fin xs.length => (y (i,.inl 0),y (i,.inr 0))

theorem table_eq (h μ xs : List E) :
    table h μ xs = xs.map fun x => (codeAt h x,codeAt μ x) := by
  unfold table
  simp only [columns_eq h μ xs.get,Sum.elim_inl,Sum.elim_inr]
  apply List.ext_getElem <;> simp

end Polynomial
end Constructions.FlockTyped
