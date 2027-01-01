module

public import constructions.FlockTyped.Arithmetic
public import constructions.FlockTyped.Values

/-! Multilinear equality weights, in low-bit-first address order.
The link, zerocheck, ring switch and opening all need the same table. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Linear
open Verity.Circuit Arithmetic
open Shape (axis prod)
open scoped Program

abbrev Size (n : Nat) := axis (2^n)

/-- Extend one equality table by the next high bit, low half first. -/
def equality : (n : Nat) → Circuit (Scalar.sum (axis n)) (Size n)
  | 0 => .ret (.ofFn fun _ => .inl 0)
  | n+1 =>
    program (one,x) do
      let (earlier,last) ← (.ret (.ofFn (Sum.elim Fin.castSucc (fun _ => Fin.last n))) :
        Circuit (axis (n+1)) ((axis n).sum Scalar)) x
      let t ← equality n (one,earlier)
      let low ← add (one,last)
      let pairs ← (.ret (.ofFn fun (i,j) => Sum.elim
        (fun _ => .inl ⟨i.val % 2^n, Nat.mod_lt _ (Nat.two_pow_pos _)⟩)
        (fun _ => .inr (if i.val.testBit n then .inr 0 else .inl 0)) j) :
        Circuit ((Size n).sum Pair) (prod (Size (n+1)) Pair)) (t,low,last)
      let entries ← mul.map (2^(n+1)) pairs
      let row ← (.ret (.ofFn fun i => (i,0)) : Circuit (prod (Size (n+1)) Scalar) (Size (n+1))) entries
      return row

variable {E : Type} [Zero E] [Add E] [Mul E]

/-- Multiply selected factors in order. The index list is public wiring. -/
def accumulateProduct : Circuit Pair Pair :=
  program xy do
    let t ← mul xy
    return (t,t)

def foldProduct {α : Type} (xs : List α) (x : α → E) (start : E) : E :=
  collect (M := Id) (Program.scan xs.length accumulateProduct)
    (Sum.elim (scalar start) fun (i,_) => x (xs.get i)) (· (.inl 0))

theorem foldProduct_eq {α : Type} (xs : List α) (x : α → E) (start : E) :
    foldProduct xs x start = xs.foldl (fun a i => a * x i) start := by
  have step (a : E) (i : α) :
      run accumulateProduct (pair a (x i)) ∘ Sum.inl = scalar (a * x i) := by
    funext j
    simp only [accumulateProduct,Function.comp_apply,run,Program.run_let,Program.run_ret,Program.feed]
    simp -index [← run.eq_def,runMul,pair,scalar]
  have h := Program.run_scan_foldl (eval := @eval E _ _ _) (test := fun _ => false)
    accumulateProduct scalar (fun i => scalar (x i)) (fun a i => a * x i) step xs start
  unfold foldProduct
  erw [collect_eq]
  exact congrFun h 0

theorem equality_eq [OfNat E 1] (n : Nat) (x : Fin n → E) :
    run (equality n) (Sum.elim (scalar 1) x) = fun i => eqAt x i.val := by
  induction n with
  | zero =>
    funext i
    simp [equality,run,Program.run_ret,Program.feed,scalar,eqAt]
  | succ n ih =>
    rw [equality]
    have parts : x ∘ (Wiring.ofFn (I := axis (n+1)) (O := (axis n).sum Scalar)
        (Sum.elim Fin.castSucc (fun _ => Fin.last n))).get =
        Sum.elim (fun i => x i.castSucc) (scalar (x (Fin.last n))) := by
      funext i
      cases i <;> simp [scalar]
    simp only [run,Program.run_let,Program.run_ret,Program.feed]
    simp -index only [← run.eq_def,Wiring.get_append,Wiring.get_left_eq,Wiring.get_right_eq,
      Wiring.get_id_eq,Function.comp_id,Linear.assoc,Sum.comp_elim,Sum.elim_comp_inl,
      Sum.elim_comp_inr,parts,ih]
    funext i
    simp only [Function.comp_apply,Wiring.get_ofFn]
    erw [Arithmetic.run.eq_def,Program.run_map,← Arithmetic.run.eq_def,runMul]
    rw [eqAt_succ]
    simp only [Function.comp_apply,Wiring.get_ofFn,Sum.elim_inl,Sum.elim_inr]
    congr 1
    · exact eqAt_congr _ fun j hj => by simp [Nat.testBit_mod_two_pow,hj]
    · split <;> simp [runAdd,scalar]

/-- Evaluate once, then read by low bits, including repeated and
out-of-range indices. This is the same addressing rule as eqAt. -/
def weightTable [OfNat E 1] (xs : List E) : Nat → E :=
  let t := collect (M := Id) (equality xs.length) (Sum.elim (scalar 1) xs.get) Vector.ofFn
  entryMod t

theorem weightTable_eq [OfNat E 1] (xs : List E) :
    weightTable xs = eqAt xs.get := by
  unfold weightTable
  erw [collect_eq,equality_eq]
  funext i
  rw [entryMod,Vector.getElem_ofFn]
  exact eqAt_congr _ fun j hj => by simp [Nat.testBit_mod_two_pow,hj]

end Constructions.FlockTyped.Linear
