module

public import constructions.FlockTyped.Arithmetic

/-! Masked Flock evaluates both padded rows and their linear combination
at the same column points. The coefficients are fed highest degree first. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
section
variable {E : Type} [Add E] [Mul E] [Zero E] {k : Nat}

/-- **The pads' code** at the column whose point is x: Σ_i y_i·x^i, by Horner's rule. -/
def codeAt (y : List E) (x : E) : E := y.foldr (fun c acc => acc * x + c) 0

/-- Σ_i a_i·y_i over the pads' entries of y. -/
def padDot (a : Fin k → E) (y : List E) : E := (List.finRange k).foldr (fun i s => a i * y.getD i 0 + s) 0
end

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

/-- Execute the same Horner step at every coefficient. The challenge
is shared across both polynomials. No table of intermediate accumulators
is needed. -/
def foldColumns (h μ xs : List E) : List (E × E) :=
  let p := (reload step).getD step
  xs.map fun x =>
    let f := fun c a => run p (Sum.elim (fun _ => x) (Sum.elim (fun _ => a) (fun _ => c))) (.inl 0)
    (h.foldr f 0, μ.foldr f 0)

theorem foldColumns_eq (h μ xs : List E) : foldColumns h μ xs = table h μ xs := by
  have one (x c a : E) :
      run step (Sum.elim (fun _ => x) (Sum.elim (fun _ => a) (fun _ => c))) (.inl 0) = a*x+c :=
    congrFun (step_eq x a c) 0
  simp only [foldColumns, reload, Program.deserialize_serialize, Option.getD_some, one, table_eq, codeAt]

@[csimp] theorem table_fold : @table = @foldColumns := by
  funext E zero add mul h μ xs
  exact (foldColumns_eq h μ xs).symm

/-- The prover combines padded coefficients and the verifier combines
opened evaluations by exactly the same operation. -/
def mix : Circuit (Scalar.sum Pair) Scalar :=
  program (β,u,v) do
    let t ← mul (β,v)
    let y ← add (u,t)
    return y

def combine (n : Nat) := mix.mapWith n

def pairValues (z : E × E) : Pair.Pos → E :=
  Sum.elim (fun _ => z.1) (fun _ => z.2)

theorem mix_eq (β : E) (z : E × E) :
    run mix (Sum.elim (fun _ => β) (pairValues z)) = fun _ => z.1 + β * z.2 := by
  funext i
  simp only [mix,run,Program.run_let,Program.run_ret,Program.feed,Function.comp_apply]
  simp -index [← run.eq_def,runAdd,runMul,pairValues]

def mixInputs (β : E) (zs : List (E × E)) : (batch zs.length Scalar Pair).Pos → E :=
  Sum.elim (fun _ => β) fun (i,j) => pairValues (zs.get i) j

def combined (β : E) (h μ : List E) : List E :=
  let zs := h.zip μ
  collect (M := Id) (combine zs.length) (mixInputs β zs) fun out =>
  List.ofFn fun i : Fin zs.length => out (i,0)

theorem combine_eq (β : E) (zs : List (E × E)) (i : Fin zs.length) :
    run (combine zs.length) (mixInputs β zs) (i,0) = (zs.get i).1 + β * (zs.get i).2 := by
  unfold combine run
  erw [Program.run_mapWith]
  exact congrFun (mix_eq β (zs.get i)) 0

theorem combined_eq (β : E) (h μ : List E) :
    combined β h μ = List.zipWith (fun u v => u + β * v) h μ := by
  unfold combined
  dsimp only
  rw [collect_eq]
  simp only [combine_eq β (h.zip μ)]
  apply List.ext_getElem <;> simp

abbrev Query := Scalar.sum Pair

/-- Compute both sides of the verifier's equation for one opening.
The caller retains the original length checks and Merkle verification. -/
def equation (n : Nat) : Circuit (((Coefficients n).sum Scalar).sum Query) Pair :=
  program ((y,β),x,u,v) do
    let lhs ← evaluate n (x,y)
    let rhs ← mix (β,u,v)
    return (lhs,rhs)

def equations (n q : Nat) := (equation n).mapWith q

theorem equation_eq (y : List E) (β x : E) (z : E × E) :
    run (equation y.reverse.length)
      (Sum.elim (Sum.elim (coefficients y) (fun _ => β)) (Sum.elim (fun _ => x) (pairValues z))) =
      pairValues (codeAt y x,z.1 + β*z.2) := by
  unfold equation run coefficients
  refine Program.run_call (evaluate_eq x y) ?_
  refine Program.run_call (mix_eq β z) ?_
  simp only [pairValues,Program.run_ret,Program.inputs_pair,Program.inputs_left,Program.inputs_right,
    Program.inputs_id,Sum.elim_inl,Sum.elim_inr]

def equationInputs (point : Nat → E) (y : List E) (β : E) (qs : List (Nat × E × E)) :
    (batch qs.length ((Coefficients y.reverse.length).sum Scalar) Query).Pos → E :=
  Sum.elim (Sum.elim (coefficients y) (fun _ => β)) fun (i,j) =>
    let q := qs.get i
    Sum.elim (fun _ => point q.1) (pairValues q.2) j

def checks (point : Nat → E) (y : List E) (β : E) (qs : List (Nat × E × E)) : List (E × E) :=
  let out := run (equations y.reverse.length qs.length) (equationInputs point y β qs)
  List.ofFn fun i : Fin qs.length => (out (i,.inl 0),out (i,.inr 0))

theorem equations_eq (point : Nat → E) (y : List E) (β : E) (qs : List (Nat × E × E))
    (i : Fin qs.length) (j : Pair.Pos) :
    run (equations y.reverse.length qs.length) (equationInputs point y β qs) (i,j) =
      pairValues (codeAt y (point (qs.get i).1),(qs.get i).2.1 + β*(qs.get i).2.2) j := by
  unfold equations run
  erw [Program.run_mapWith]
  exact congrFun (equation_eq y β (point (qs.get i).1) (qs.get i).2) j

theorem checks_eq (point : Nat → E) (y : List E) (β : E) (qs : List (Nat × E × E)) :
    checks point y β qs = qs.map fun (i,u,v) => (codeAt y (point i),u + β*v) := by
  unfold checks
  dsimp only
  simp only [equations_eq point y β qs,pairValues,Sum.elim_inl,Sum.elim_inr]
  apply List.ext_getElem <;> simp

end Polynomial
end Constructions.FlockTyped
