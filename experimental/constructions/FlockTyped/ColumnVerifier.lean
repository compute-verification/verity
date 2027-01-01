module

public import constructions.FlockTyped.BasisVerifier

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Switch
open Verity.Circuit Arithmetic Linear
open Shape (axis prod)
open scoped Program

variable {E : Type} [Zero E] [Add E] [Mul E]

def number (v : Bool ⊕ E) : E := Sum.elim (fun _ => 0) id v

def markedEval {n : Nat} (g : Gate n) (x : Fin n → Bool ⊕ E) : Bool ⊕ E :=
  .inr (eval g (number ∘ x))

def marked {A : Type} : Bool ⊕ A → Bool := Sum.elim id (fun _ => false)

def termWires (t : Bool × E) : Pair.Pos → Bool ⊕ E := pair (.inl t.1) (.inr t.2)

def addMarked : Circuit (Scalar.sum Pair) Pair :=
  let plus : Circuit (Scalar.sum Pair) Pair :=
    program (s,flag,x) do
      let y ← add (s,x)
      return (y,y)
  .branch (.inr (.inl 0)) plus (.ret (.append (.left _ (.id _)) (.left _ (.id _))))

theorem addMarked_eq (s : E) (t : Bool × E) :
    addMarked.run (@markedEval E _ _ _) marked (Sum.elim (scalar (.inr s)) (termWires t)) ∘ Sum.inl =
      scalar (.inr (if t.1 then s + t.2 else s)) := by
  rcases t with ⟨b,x⟩
  funext i
  cases b <;> simp only [addMarked,Program.run_branch,marked,Sum.elim_inr,termWires,pair,
    Sum.elim_inl, scalar, Bool.false_eq_true, ↓reduceIte, Program.run_let, Program.run_ret,
    Program.inputs_pair, Program.inputs_left, Program.inputs_right, Program.inputs_id,Function.comp_apply]
  all_goals simp [add,Program.binary,Program.run_seq,Program.run_prim,Program.run_ret,
    Program.feed,markedEval,eval,number]

abbrev Terms (n : Nat) := prod (axis n) Pair

def updateColumn (n : Nat) : Circuit (Scalar.sum (Scalar.sum (Terms n))) Scalar :=
  program (stay,a,terms) do
    let start ← mul (a,stay)
    let (result,unused) ← Program.scan n addMarked (start,terms)
    return result

theorem start_eq (a b : E) :
    mul.run (@markedEval E _ _ _) marked (pair (.inr a) (.inr b)) = scalar (.inr (a*b)) := by
  funext i
  simp [mul,Program.binary,Program.run_seq,Program.run_prim,Program.run_ret,Program.feed,
    markedEval,number,eval,pair,scalar]

theorem updateColumn_eq {T : Type} (ts : List T) (f : T → Bool × E) (stay a : E) :
    (updateColumn ts.length).run (@markedEval E _ _ _) marked
      (Sum.elim (scalar (.inr stay)) (Sum.elim (scalar (.inr a)) fun (j,l) => termWires (f (ts.get j)) l)) =
      scalar (.inr (ts.foldl (fun s j => if (f j).1 then s + (f j).2 else s) (a*stay))) := by
  have h := Program.run_scan_foldl (eval := (@markedEval E _ _ _)) (test := marked)
    addMarked (fun v => scalar (.inr v)) (fun j => termWires (f j))
    (fun s j => if (f j).1 then s + (f j).2 else s) (fun s j => addMarked_eq s (f j)) ts (a*stay)
  unfold updateColumn
  refine Program.run_call (start_eq a stay) ?_
  erw [Program.run_let, Program.run_ret]
  erw [Program.inputs_right,Program.inputs_left,Program.inputs_id]
  erw [Program.inputs_pair,Program.inputs_right,Program.inputs_id,Program.inputs_left,
    Program.inputs_right,Program.inputs_right,Program.inputs_id]
  exact h


abbrev ColumnRows (k n : Nat) := prod (axis k) (Scalar.sum (Terms n))

def updateColumns (k n : Nat) : Circuit (Pair.sum (ColumnRows k n)) (prod (axis k) Scalar) :=
  program ((one,r),rows) do
    let stay ← add (one,r)
    let out ← (updateColumn n).mapWith k (stay,rows)
    return out

def columnInput {T : Type} {k : Nat} (ts : List T) (one r : E) (a : Fin k → E)
    (term : Fin k → T → Bool × E) : (Pair.sum (ColumnRows k ts.length)).Pos → Bool ⊕ E :=
  Sum.elim (pair (.inr one) (.inr r)) fun (i,j) =>
    Sum.elim (scalar (.inr (a i))) (fun (v,l) => termWires (term i (ts.get v)) l) j

theorem updateColumns_eq {T : Type} {k : Nat} (ts : List T) (one r : E) (a : Fin k → E)
    (term : Fin k → T → Bool × E) (i : Fin k) :
    (updateColumns k ts.length).run (@markedEval E _ _ _) marked
      (columnInput ts one r a term) (i,0) =
      (.inr (ts.foldl (fun s j => if (term i j).1 then s + (term i j).2 else s)
        (a i * (one + r)))) := by
  have h : add.run (@markedEval E _ _ _) marked (pair (.inr one) (.inr r)) =
      scalar (.inr (one+r)) := by
    funext j
    simp [add,Program.binary,Program.run_seq,Program.run_prim,Program.run_ret,Program.feed,
      markedEval,number,eval,pair,scalar]
  unfold updateColumns columnInput
  erw [Program.run_let,Program.inputs_pair,Program.inputs_left,Program.inputs_left,Program.inputs_id,
    Program.inputs_left,Program.inputs_right,Program.inputs_id]
  simp only [Sum.elim_inl, Sum.elim_inr, pair] at h ⊢
  erw [h,Program.run_let,Program.run_ret,Program.inputs_right,Program.inputs_id]
  simp only [Sum.elim_inr]
  erw [Program.inputs_pair,Program.inputs_right,Program.inputs_id,Program.inputs_left,
    Program.inputs_right,Program.inputs_id,Program.run_mapWith]
  exact congrFun (updateColumn_eq ts (term i) (one+r) (a i)) 0


def multiplyRight : Circuit Pair Scalar :=
  program (x,y) do
    let z ← mul (y,x)
    return z

def scaleBasis (p : Packing E) (x : E) : Vector E 128 :=
  collect (M := Id) (mapScalar multiplyRight 128)
    (Sum.elim (scalar x) fun (i,_) => p.basis i) Vector.ofFn

theorem scaleBasis_eq (p : Packing E) (x : E) :
    scaleBasis p x = Vector.ofFn fun i => p.basis i * x := by
  unfold scaleBasis
  rw [collect_eq]
  apply congrArg Vector.ofFn
  funext i
  erw [mapScalar_eq multiplyRight 128 (scalar x) (fun i => scalar (p.basis i)) i]
  simp [multiplyRight,run,Program.run_let,Program.run_ret,Program.feed,mul,Program.binary,
    Program.run_seq,Program.run_prim,eval]
  erw [Wiring.get_append_left,Wiring.get_append_right,Wiring.get_right,Wiring.get_left]
  rfl

def applyColumns {k : Nat} (one r : E) (a : Fin k → E) (use : Fin k → Fin k → Bool) :
    Vector E k :=
  let js := List.finRange k
  let x := columnInput js one r a (fun i j => (use i j,a j))
  let p := updateColumns k js.length
  let q := (reload p).getD p
  let out := Program.evaluate (@markedEval E _ _ _) marked q x
  Vector.ofFn fun i => number (out (i,0))

theorem applyColumns_eq {k : Nat} (one r : E) (a : Fin k → E) (use : Fin k → Fin k → Bool) :
    applyColumns one r a use = Vector.ofFn fun i =>
      Fin.foldl k (fun s j => if use i j then s + a j else s) (a i * (one + r)) := by
  unfold applyColumns
  simp only [reload,Program.deserialize_serialize,Option.getD_some,← Program.run_eq_evaluate]
  apply congrArg Vector.ofFn
  funext i
  erw [updateColumns_eq (List.finRange k) one r a (fun i j => (use i j,a j)) i,
    Fin.foldl_eq_finRange_foldl]
  rfl

end Constructions.FlockTyped.Switch
