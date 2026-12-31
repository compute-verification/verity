module

public import constructions.FlockTyped.Pads
public import constructions.FlockTyped.InnerProgram

/-! Batch affine equations coordinate by coordinate, including the constant.
A single challenge is shared across each row. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Batching
open Verity.Circuit Arithmetic
open Shape (axis prod batch)
open scoped Program

abbrev State (k : Nat) := prod (axis (k+1)) Scalar
abbrev Row (k : Nat) := batch (k+1) Scalar Pair

def update : Circuit (Scalar.sum (Scalar.sum Pair)) Scalar :=
  program (g,s,l,r) do
    let u ← add (l,r)
    let (v,unused) ← Lanes.accumulate (s,u,g)
    return v

def group (k : Nat) : Circuit ((State k).sum (Row k)) (batch (k+1) Scalar (Scalar.sum Pair)) :=
  .ret (.ofFn (Sum.elim (fun g => .inr (.inl g)) fun (i,j) =>
    Sum.elim (fun s => .inl (i,s)) (fun p => .inr (.inr (i,p))) j))

def step (k : Nat) : Circuit ((State k).sum (Row k)) ((State k).sum (State k)) :=
  program input do
    let args ← group k input
    let s ← update.mapWith (k+1) args
    return (s,s)

variable {E : Type} [Add E] [Mul E] [Zero E] {k : Nat}

def coord (a : Affine E k) : Fin (k+1) → E := Fin.cases a.const a.coeff

def state (a : Affine E k) : (State k).Pos → E := fun (i,_) => coord a i

def row (e : Equation (Affine E k) × E) : (Row k).Pos → E :=
  Sum.elim (fun _ => e.2) fun (i,j) => Polynomial.pairValues (coord e.1.1 i,coord e.1.2 i) j

theorem update_eq (g s l r : E) :
    run update (Sum.elim (fun _ => g) (Sum.elim (fun _ => s) (Polynomial.pairValues (l,r)))) =
      fun _ => s + (l+r)*g := by
  funext i
  simp only [update,Lanes.accumulate,run,Program.run_let,Program.run_ret,Program.feed]
  simp -index [← run.eq_def,runAdd,runMul,Polynomial.pairValues]

theorem group_eq (a : Affine E k) (e : Equation (Affine E k) × E) :
    run (group k) (Sum.elim (state a) (row e)) =
      Sum.elim (fun _ => e.2) fun (i,b) => Sum.elim (fun _ => coord a i)
        (Polynomial.pairValues (coord e.1.1 i,coord e.1.2 i)) b := by
  funext q
  simp only [run,group,Program.run_ret,Program.feed,Function.comp_apply]
  erw [Wiring.get_ofFn]
  rcases q with g | ⟨i,b⟩
  · rfl
  · cases b <;> rfl

theorem step_eq (a : Affine E k) (e : Equation (Affine E k) × E) :
    run (step k) (Sum.elim (state a) (row e)) ∘ Sum.inl = state (a + (e.1.1 + e.1.2) * e.2) := by
  funext ⟨i,j⟩
  simp only [step,run,Function.comp_apply,Program.run_let,Program.run_ret,Program.inputs_pair,
    Program.inputs_right,Program.inputs_id,Sum.elim_inl,Sum.elim_inr]
  erw [Program.run_mapWith]
  have route := group_eq a e
  unfold run at route
  rw [route]
  refine Eq.trans (congrFun (update_eq e.2 (coord a i) (coord e.1.1 i) (coord e.1.2 i)) j) ?_
  cases i using Fin.cases <;> rfl

/-- The complete batched form, read from the reloaded scan. -/
def combine (rows : List (Equation (Affine E k))) (γ : List E) : Affine E k :=
  let xs := rows.zip γ
  let p := Program.scan xs.length (step k)
  Polynomial.collect (M := Id) ((reload p).getD p)
    (Sum.elim (state 0) fun (i,j) => row (xs.get i) j) fun out =>
      ⟨out (.inl (0,0)), fun i => out (.inl (i.succ,0))⟩

theorem combine_eq (rows : List (Equation (Affine E k))) (γ : List E) :
    combine rows γ = (rows.zip γ).foldl (fun a e => a + (e.1.1 + e.1.2) * e.2) 0 := by
  let xs := rows.zip γ
  have h := Program.run_scan_foldl (eval := @eval E _ _ _) (test := fun _ => false)
    (step k) state row (fun a e => a + (e.1.1 + e.1.2) * e.2) step_eq xs 0
  simp only [combine, reload, Program.deserialize_serialize, Option.getD_some]
  exact congrArg (fun f => (⟨f (0,0),fun i => f (i.succ,0)⟩ : Affine E k)) h

end Constructions.FlockTyped.Batching
