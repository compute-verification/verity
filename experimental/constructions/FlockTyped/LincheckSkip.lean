module

public import constructions.FlockTyped.LincheckSession

/-! Two scans evaluate all Lagrange numerators. Each node uses the
product strictly before it and the product strictly after it. Start one
scan with the inverse denominator shared by the nodes of an additive
subspace. The same circuit works when the challenge equals a node. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Linear
open Verity.Circuit Arithmetic
open Shape (axis prod)
open scoped Program

abbrev Basis (n : Nat) := Pair.sum (axis n)

def factor : Circuit (Pair.sum Scalar) (Pair.sum Scalar) :=
  program (state,node) do
    let (x,p) ← wires Pair state
    let t ← add (x,node)
    let q ← mul (p,t)
    let next ← wires Pair (x,q)
    return (next,p)

def partials (k : Nat) : Circuit (Pair.sum (axis k)) (axis k) :=
  program (state,nodes) do
    let xs ← (.ret (.ofFn Prod.fst) : Circuit (axis k) (prod (axis k) Scalar)) nodes
    let (unused,ys) ← scan k factor (state,xs)
    let out ← (.ret (.ofFn fun i => (i,0)) : Circuit (prod (axis k) Scalar) (axis k)) ys
    return out

def backwards (n : Nat) : Circuit (axis n) (axis n) := .ret (.ofFn Fin.rev)

def interpolate (n : Nat) : Circuit (Scalar.sum (Basis n)) (axis n) :=
  program (x,(scale,one),nodes) do
    let reverse ← backwards n nodes
    let left ← partials n ((x,scale),nodes)
    let right ← partials n ((x,one),reverse)
    let suffix ← backwards n right
    let ws ← pointwise mul n (left,suffix)
    return ws

variable {E : Type} [Zero E] [Add E] [Mul E]

def before : {k : Nat} → (Fin k → E) → E → E → Fin k → E
  | 0, _, _, _, i => i.elim0
  | _+1, _, _, p, ⟨0,_⟩ => p
  | _+1, v, x, p, ⟨i+1,h⟩ =>
      before (fun j => v j.succ) x (p * (x + v 0)) ⟨i,Nat.lt_of_succ_lt_succ h⟩

def weights {n : Nat} (nodes : Fin n → E) (scale one x : E) (i : Fin n) :=
  before nodes x scale i * before (nodes ∘ Fin.rev) x one i.rev

def basis {n : Nat} (nodes : Fin n → E) (scale one : E) : (Basis n).Pos → E :=
  Sum.elim (pair scale one) nodes

theorem factor_eq (x p a : E) :
    run factor (Sum.elim (pair x p) (scalar a)) =
      Sum.elim (pair x (p * (x+a))) (scalar p) := by
  funext i
  rcases i with (i | i) | i <;>
    simp only [factor, wires, run, Program.run_let, Program.run_ret, Program.feed] <;>
    simp -index [← run.eq_def, runMul, runAdd, pair, scalar]

def factors {k : Nat} (v : Fin k → E) (x p : E) : (Shape.batch k Pair Scalar).Pos → E :=
  Sum.elim (pair x p) fun (i,_) => v i

theorem prefixes {k : Nat} (v : Fin k → E) (x p : E) (i : Fin k) :
    run (.scan k factor) (factors v x p) (.inr (i,0)) = before v x p i := by
  induction k generalizing p with
  | zero => exact i.elim0
  | succ k ih =>
    cases i using Fin.cases with
    | zero => exact congrFun (factor_eq x p (v 0)) (.inr 0)
    | succ i =>
      let next := run factor (Sum.elim (pair x p) (scalar (v 0)))
      let tail : (Shape.batch k Pair Scalar).Pos → E :=
        Sum.elim (fun s => next (.inl s)) (fun (j,_) => v j.succ)
      change run (.scan k factor) tail (.inr (i,0)) = _
      have h : tail = factors (fun j => v j.succ) x (p * (x + v 0)) := by
        unfold tail next
        erw [factor_eq x p (v 0)]
        rfl
      rw [h]
      exact ih _ _ i

theorem partials_eq {k : Nat} (v : Fin k → E) (x p : E) :
    run (partials k) (Sum.elim (pair x p) v) = before v x p := by
  simp only [partials,run,Program.run_let,Program.run_ret,Program.feed]
  simp -index only [← run.eq_def, Wiring.get_append,Wiring.get_left_eq,Wiring.get_right_eq,Wiring.get_id_eq,Function.comp_id,assoc,
    Sum.comp_elim,Sum.elim_comp_inl,Sum.elim_comp_inr]
  funext i
  simp -index only [Function.comp_apply, Wiring.get_ofFn]
  have h : v ∘ (Wiring.ofFn (I := axis k) (O := prod (axis k) Scalar) Prod.fst).get =
      fun (j,_) => v j := by funext j; simp
  erw [h]
  exact prefixes v x p i

theorem backwards_eq {n : Nat} (x : Fin n → E) : run (backwards n) x = x ∘ Fin.rev := by
  funext i
  simp [backwards,run,Program.run_ret,Program.feed]

theorem interpolate_eq {n : Nat} (nodes : Fin n → E) (scale one x : E) :
    run (interpolate n) (Sum.elim (scalar x) (basis nodes scale one)) = weights nodes scale one x := by
  unfold interpolate run basis
  refine Program.run_call (backwards_eq nodes) ?_
  refine Program.run_call (partials_eq nodes x scale) ?_
  refine Program.run_call (partials_eq (nodes ∘ Fin.rev) x one) ?_
  refine Program.run_call (backwards_eq (before (nodes ∘ Fin.rev) x one)) ?_
  refine Program.run_call (pointwise_eq mul (before nodes x scale)
    (before (nodes ∘ Fin.rev) x one ∘ Fin.rev)) ?_
  rw [Program.run_ret,Program.inputs_right,Program.inputs_id]
  funext i
  simp only [Sum.elim_inr,runMul,pair,scalar,Sum.elim_inl,weights,Function.comp_apply]

end Constructions.FlockTyped.Linear
