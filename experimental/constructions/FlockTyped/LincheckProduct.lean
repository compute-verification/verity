module

public import constructions.FlockTyped.LincheckResult

/-! Both parties read a row at the final challenge. The verifier also reads
it against its independent coefficients. Preserve the order of the sum. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Linear
open Verity.Circuit Arithmetic
open Shape (axis prod)
open scoped Program

def pointwise (p : Circuit Pair Scalar) (k : Nat) : Circuit (Tables k) (axis k) :=
  program rows do
    let ps ← (.ret (.ofFn fun (i,j) => Sum.map (fun _ => i) (fun _ => i) j) :
      Circuit (Tables k) (prod (axis k) Pair)) rows
    let sums ← p.map k ps
    let result ← (.ret (.ofFn fun i => (i,0)) : Circuit (prod (axis k) Scalar) (axis k)) sums
    return result

def mac : Circuit (Scalar.sum Pair) Pair :=
  program (s,x,y) do
    let t ← mul (x,y)
    let a ← add (t,s)
    return (a,a)

def product (k : Nat) : Circuit (Tables k) Scalar :=
  program xy do
    let z ← zero _ xy
    let xs ← (.ret (.ofFn fun (i,j) => Sum.map (fun _ => i.rev) (fun _ => i.rev) j) :
      Circuit (Tables k) (prod (axis k) Pair)) xy
    let (s,unused) ← scan k mac (z,xs)
    return s

def initial : Circuit (Pair.sum Pair) Scalar :=
  program (claims,α,β) do
    let (a,b) ← wires Pair claims
    let p ← mul (a,α)
    let q ← add (p,b)
    let u ← add (q,β)
    return u

variable {E : Type} [Zero E] [Add E] [Mul E]

theorem pointwise_eq {k : Nat} (p : Circuit Pair Scalar) (a b : Fin k → E) :
    run (pointwise p k) (Sum.elim a b) = fun i => run p (pair (a i) (b i)) 0 := by
  funext i
  simp only [pointwise,run,Program.run_let,Program.run_ret,Program.feed]
  simp -index only [Function.comp_apply,Wiring.get_ofFn,Wiring.get_right,
    Wiring.get_id,Sum.elim_inr]
  erw [Program.run_map]
  congr 1
  funext j
  cases j <;> simp [pair,scalar]

theorem initial_eq (a b α β : E) :
    run initial (Sum.elim (pair a b) (pair α β)) = scalar (a * α + b + β) := by
  funext i
  simp only [initial, wires, run, Program.run_let, Program.run_ret, Program.feed]
  simp -index [← run.eq_def, runAdd, runMul, pair, scalar]

theorem mac_eq (s : Scalar.Pos → E) (x y : E) :
    run mac (Sum.elim s (pair x y)) (.inl 0) = x*y + s 0 := by
  simp only [mac, run, Program.run_let, Program.run_ret, Program.feed]
  simp -index [← run.eq_def, runAdd, runMul, pair, scalar]

theorem product_eq (k : Nat) (x y : Nat → E) :
    run (product k) (tables k x y) = scalar (sum k fun i => x i * y i) := by
  have xy : tables k x y ∘ (Wiring.ofFn (I := Tables k) (O := prod (axis k) Pair)
      (fun (i,j) => Sum.map (fun _ => i.rev) (fun _ => i.rev) j)).get =
      fun (i,j) => pair (x i.rev.val) (y i.rev.val) j := by
    funext ⟨i,j⟩
    rw [Function.comp_apply, Wiring.get_ofFn]
    cases j <;> rfl
  simp only [product, run, Program.run_let, Program.run_ret, Program.feed]
  simp -index only [← run.eq_def, Wiring.get_append, Wiring.get_left_eq, Wiring.get_right_eq, Wiring.get_id_eq, Function.comp_id, assoc,
    Sum.comp_elim, Sum.elim_comp_inl, Sum.elim_comp_inr, xy, zeros]
  funext i
  have hi : i = 0 := Subsingleton.elim _ _
  subst i
  change run (.scan k mac) (Program.reverseInputs (S := Scalar) (X := Pair) k (scalar 0)
    (fun i => pair (x i) (y i))) (.inl 0) = _
  exact Program.run_scan_foldr (eval := eval) (test := fun _ => false) mac (fun i => pair (x i) (y i)) k (scalar 0) 0
    (fun i a => x i * y i + a) (fun s i => mac_eq s _ _)

abbrev Row := axis 64

theorem product_fin (k : Nat) (u v : Fin k → E) :
    run (product k) (Sum.elim u v) =
      scalar ((List.finRange k).foldr (fun i acc => u i * v i + acc) 0) := by
  let ext (f : Fin k → E) (i : Nat) := if h : i < k then f ⟨i,h⟩ else 0
  have e : Sum.elim u v = tables k (ext u) (ext v) := by
    funext i
    cases i <;> simp [ext,tables]
  rw [e,product_eq]
  have f : List.range k = (List.finRange k).map Fin.val := by
    apply List.ext_getElem <;> simp
  simp [sum,f,List.foldr_map,ext]

theorem readRow (u : Fin 64 → E) (v : Nat → E) :
    run (product 64) (Sum.elim u (fun i => v i.val)) = scalar (dot u v) :=
  product_fin 64 u (fun i => v i.val)

end Constructions.FlockTyped.Linear
