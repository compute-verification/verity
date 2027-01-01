module

public import constructions.FlockTyped.RingSwitchProgram
public import constructions.FlockTyped.OpeningVerifier
public import constructions.FlockTyped.ZerocheckRounds

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Switch
open Verity.Circuit Arithmetic Linear
open Shape (axis prod)
open scoped Program

variable {E : Type} [Zero E] [Add E] [Mul E]

def innerProduct (k : Nat) : Circuit (Tables k) Scalar :=
  let is := List.finRange k
  let rows : Circuit (Tables k) (prod (axis is.length) Pair) :=
    .ret (.ofFn fun (i,j) => Sum.map (fun _ => is.get i) (fun _ => is.get i) j)
  program xy do
    let s ← zero _ xy
    let pairs ← rows xy
    let (total,unused) ← scan is.length Lanes.accumulate (s,pairs)
    return total

theorem innerProduct_eq (k : Nat) (x y : Fin k → E) :
    run (innerProduct k) (Sum.elim x y) =
      scalar ((List.finRange k).foldl (fun a i => a + x i * y i) 0) := by
  let is := List.finRange k
  have h := Program.run_scan_foldl (eval := @eval E _ _ _) (test := fun _ => false)
    Lanes.accumulate scalar (fun i => pair (x i) (y i)) (fun a i => a + x i * y i)
    (fun a i => Lanes.accumulate_eq a (x i,y i)) is 0
  have rows : Sum.elim x y ∘ (Wiring.ofFn (I := Tables k) (O := prod (axis is.length) Pair)
      (fun (i,j) => Sum.map (fun _ => is.get i) (fun _ => is.get i) j)).get =
      fun (i,j) => pair (x (is.get i)) (y (is.get i)) j := by
    funext ⟨i,j⟩
    rw [Function.comp_apply, Wiring.get_ofFn]
    cases j <;> rfl
  simp only [innerProduct, run, Program.run_let, Program.run_ret, Program.feed]
  simp -index only [← run.eq_def,Wiring.get_append,Wiring.get_left_eq,Wiring.get_right_eq,
    Wiring.get_id_eq,Function.comp_id,Linear.assoc,Sum.comp_elim,Sum.elim_comp_inl,
    Sum.elim_comp_inr,zeros]
  simp only [is] at rows
  rw [rows]
  exact h

abbrev Plane := prod Slices Slices

def projectColumn : Circuit (Tables 128) Scalar :=
  program (basis,bits) do
    let y ← innerProduct 128 (bits,basis)
    return y

theorem projectColumn_eq (b x : Fin 128 → E) :
    run projectColumn (Sum.elim b x) =
      scalar ((List.finRange 128).foldl (fun a i => a + x i * b i) 0) := by
  unfold projectColumn run
  refine Program.run_call (innerProduct_eq 128 x b) ?_
  rw [Program.run_ret, Program.inputs_right, Program.inputs_id]
  simp only [Sum.elim_inr]

def mapScalar {S X : Shape} (p : Circuit (S.sum X) Scalar) (n : Nat) :
    Circuit (S.sum (prod (axis n) X)) (axis n) :=
  p.mapWith n ≫ .ret (.ofFn fun i => (i,0))

theorem mapScalar_eq {S X : Shape} (p : Circuit (S.sum X) Scalar) (n : Nat)
    (s : S.Pos → E) (x : Fin n → X.Pos → E) (i : Fin n) :
    run (mapScalar p n) (Sum.elim s fun (i,j) => x i j) i =
      run p (Sum.elim s (x i)) 0 := by
  unfold mapScalar run
  erw [Program.run_seq,Program.run_ret]
  unfold Program.feed
  erw [Function.comp_apply,Wiring.get_ofFn,Program.run_mapWith]
  rfl

def columns : Circuit (Slices.sum Plane) Slices :=
  program (basis,rows) do
    let cols ← (.ret (Wiring.transpose Slices Slices) : Circuit Plane Plane) rows
    let ys ← mapScalar projectColumn 128 (basis,cols)
    return ys

theorem columns_eq (b : Fin 128 → E) (x : Fin 128 → Fin 128 → E) :
    run columns (Sum.elim b fun (v,u) => x v u) =
      fun u => (List.finRange 128).foldl (fun a v => a + x v u * b v) 0 := by
  have tr : run (.ret (Wiring.transpose Slices Slices)) (fun (v,u) => x v u) =
      fun (u,v) => x v u := by
    funext ⟨u,v⟩
    rw [run,Program.run_ret,Program.feed,Function.comp_apply,Wiring.get_transpose]
  have h := funext (mapScalar_eq projectColumn 128 b (fun u v => x v u))
  unfold columns run
  refine Program.run_call tr ?_
  refine Program.run_call h ?_
  rw [Program.run_ret,Program.inputs_right,Program.inputs_id]
  funext u
  exact congrFun (projectColumn_eq b (fun v => x v u)) 0

def projectClaim : Circuit ((Scalar.sum Slices).sum (Plane.sum Point)) Scalar :=
  program ((one,basis),rows,r) do
    let cols ← columns (basis,rows)
    let eq ← Zerocheck.equality 7 (one,r)
    let beta ← innerProduct 128 (cols,eq)
    return beta

variable [OfNat E 1]

theorem projectClaim_eq (b : Fin 128 → E) (x : Fin 128 → Fin 128 → E) (r : Fin 7 → E) :
    run projectClaim (Sum.elim (Sum.elim (scalar 1) b) (Sum.elim (fun (v,u) => x v u) r)) =
      scalar ((List.finRange 128).foldl (fun a u => a +
        (List.finRange 128).foldl (fun a v => a + x v u * b v) 0 * eqAt r u.val) 0) := by
  unfold projectClaim run
  refine Program.run_call (columns_eq b x) ?_
  refine Program.run_call (Zerocheck.equality_eq 7 r) ?_
  refine Program.run_call (innerProduct_eq 128
    (fun u => (List.finRange 128).foldl (fun a v => a + x v u * b v) 0)
    (fun u => eqAt r u.val)) ?_
  rw [Program.run_ret, Program.inputs_right, Program.inputs_id]
  simp only [Sum.elim_inr]

abbrev Projection (k : Nat) :=
  ((Scalar.sum Slices).sum (prod (axis k) (Plane.sum Point))).sum (axis k)

def total (k : Nat) : Circuit (Projection k) Scalar :=
  program ((params,claims),batch) do
    let values ← mapScalar projectClaim k (params,claims)
    let result ← innerProduct k (values,batch)
    return result

variable (p : Packing E) (S : Constraints) (m : RingSwitchResponse E S) (c : RingSwitchCoins E S)

def projectionInput : (Projection S.claims).Pos → E :=
  Sum.elim (Sum.elim (Sum.elim (scalar 1) p.basis) fun (i,j) =>
    Sum.elim (fun (v,u) => p.coordinate u (m.slices i v)) (c.points i) j) c.batch

theorem total_eq : run (total S.claims) (projectionInput p S m c) = scalar (switchTotal p S m c) := by
  let x := fun i (v u : Fin 128) => p.coordinate u (m.slices i v)
  have h := funext (mapScalar_eq projectClaim S.claims (Sum.elim (scalar 1) p.basis)
    (fun i => Sum.elim (fun (v,u) => x i v u) (c.points i)))
  let beta := fun i => (List.finRange 128).foldl (fun a u => a +
    (List.finRange 128).foldl (fun a v => a + x i v u * p.basis v) 0 * eqAt (c.points i) u.val) 0
  replace h := h.trans (show _ = beta from funext fun i =>
    congrFun (projectClaim_eq p.basis (x i) (c.points i)) 0)
  unfold total run projectionInput
  refine Program.run_call h ?_
  refine Program.run_call (innerProduct_eq S.claims beta c.batch) ?_
  rw [Program.run_ret,Program.inputs_right,Program.inputs_id]
  simp only [Sum.elim_inr]
  rfl

abbrev Factors := (axis 64).sum Pair

def factors : Wiring Factors (prod Slices Pair) :=
  .ofFn fun (v,j) => Sum.elim (fun _ => Sum.inl ⟨v.val % 64,Nat.mod_lt _ (by decide)⟩)
    (fun i => Sum.inr (if v.val / 64 = 1 then Sum.inl i else Sum.inr i)) j

def weights : Circuit Factors Slices :=
  .ret factors ≫ mul.map 128 ≫ .ret (.ofFn fun i => (i,0))

variable {A : Type} (cl : Claim E A S)

theorem weights_eq :
    run weights (Sum.elim cl.skip (pair cl.low (1 + cl.low))) = switchWeight cl := by
  funext v
  unfold weights run
  erw [Program.run_seq,Program.run_seq,Program.run_ret,Program.run_ret factors]
  unfold Program.feed
  erw [Function.comp_apply,Wiring.get_ofFn,Program.run_map]
  rw [← run.eq_def,runMul]
  simp only [factors,Function.comp_apply,Wiring.get_ofFn,Sum.elim_inl,Sum.elim_inr,switchWeight]
  split <;> rfl

abbrev ClaimInput := Scalar.sum ((axis 64).sum Slices)

def evaluateClaim : Circuit (Scalar.sum ClaimInput) Scalar :=
  program (one,low,skip,slices) do
    let high ← add (one,low)
    let w ← weights (skip,low,high)
    let y ← innerProduct 128 (slices,w)
    return y

theorem evaluateClaim_eq (s : Fin 128 → E) :
    run evaluateClaim (Sum.elim (scalar 1) (Sum.elim (scalar cl.low) (Sum.elim cl.skip s))) =
      scalar ((List.finRange 128).foldl (fun a v => a + s v * switchWeight cl v) 0) := by
  have h : run add (pair 1 cl.low) = scalar (1 + cl.low) := funext fun i => runAdd _ i
  unfold evaluateClaim run
  refine Program.run_call h ?_
  refine Program.run_call (weights_eq S cl) ?_
  refine Program.run_call (innerProduct_eq 128 s (switchWeight cl)) ?_
  rw [Program.run_ret,Program.inputs_right,Program.inputs_id]
  simp only [Sum.elim_inr]

variable (cs : Fin S.claims → Claim E A S) [Sent E A] (form : BasisForm E S)

abbrev Inputs (k : Nat) := (Projection k).sum (Scalar.sum (prod (axis k) ClaimInput))
abbrev Results (k : Nat) := Scalar.sum (axis k)

/-- Both sides use the same response. Neither depends on the other's result. -/
def verifyClaims (k : Nat) :
    Circuit (Inputs k) (Results k) :=
  (total k).parallel (mapScalar evaluateClaim k)

def arguments : (Inputs S.claims).Pos → E :=
  let args := fun i => Sum.elim (scalar (cs i).low) (Sum.elim (cs i).skip (m.slices i))
  Sum.elim (projectionInput p S m c) (Sum.elim (scalar 1) fun (i,j) => args i j)

def result (y : (Results S.claims).Pos → E) : Batched E A S form.Basis × List (Equation A) :=
  (⟨(Sent.zero E : A) + y (.inl 0), form.of cs c⟩,
    (List.finRange S.claims).map fun i => ((Sent.zero E : A) + y (.inr i), (cs i).value))

theorem result_eq :
    result S c cs form (run (verifyClaims S.claims) (arguments p S m c cs)) =
      checkRingSwitch p S cs m c form := by
  conv => rhs; simp [checkRingSwitch]
  simp only [result,arguments,verifyClaims,run]
  erw [Program.run_parallel]
  simp only [← run.eq_def,total_eq,Sum.elim_inl,Sum.elim_inr]
  congr 1
  apply List.map_congr_left
  intro i _
  rw [mapScalar_eq evaluateClaim S.claims (scalar 1)
    (fun j => Sum.elim (scalar (cs j).low) (Sum.elim (cs j).skip (m.slices j))) i,
    evaluateClaim_eq S (cs i)]
  rfl

def checkClaims : Batched E A S form.Basis × List (Equation A) :=
  collect (M := Id) (verifyClaims S.claims) (arguments p S m c cs) (result S c cs form)

theorem checkClaims_eq : checkClaims p S m c cs form = checkRingSwitch p S cs m c form := by
  rw [checkClaims,collect_eq,result_eq]

end Constructions.FlockTyped.Switch
