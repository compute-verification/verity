module

public import verity.circuits.Combinators

/-! Unsigned 64-bit arithmetic for finite programs. The constants and shift
counts are part of the serialized code. Addition wraps modulo 2^64. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.Common.Word64
open Verity.Circuit
open Shape (axis prod)
open scoped Program

inductive Gate : Nat → Type where
  | literal (n : Nat) : Gate 0
  | complement : Gate 1
  | isZero : Gate 1
  | rotate (n : Nat) : Gate 1
  | shift (n : Nat) : Gate 1
  | add : Gate 2
  | xor : Gate 2
  | and : Gate 2

instance : GateCodec Gate where
  id := 0x573634
  encode g := match g with
    | .literal n => n
    | .complement => 0
    | .isZero => 1
    | .rotate n => 2*n+2
    | .shift n => 2*n+3
    | .add => 0
    | .xor => 1
    | .and => 2
  decode
    | 0,n => some (.literal n)
    | 1,0 => some .complement
    | 1,1 => some .isZero
    | 1,n+2 => if n % 2 = 0 then some (.rotate (n/2)) else some (.shift (n/2))
    | 2,0 => some .add
    | 2,1 => some .xor
    | 2,2 => some .and
    | _,_ => none
  decode_encode := by
    intro n g
    cases g <;> first | rfl | (simp only; split <;> first | contradiction | congr 2 <;> omega)

def eval : ∀ {n}, Gate n → (Fin n → UInt64) → UInt64
  | _, .literal n, _ => n.toUInt64
  | _, .complement, x => ~~~x 0
  | _, .isZero, x => if x 0 = 0 then 1 else 0
  | _, .rotate n, x => x 0 >>> n.toUInt64 ||| x 0 <<< (64 - n.toUInt64)
  | _, .shift n, x => x 0 >>> n.toUInt64
  | _, .add, x => x 0 + x 1
  | _, .xor, x => x 0 ^^^ x 1
  | _, .and, x => x 0 &&& x 1

abbrev Code := Program Gate
abbrev Limb := axis 1
abbrev Pair := Limb.sum Limb
def plus := Program.binary Gate.add
def xor := Program.binary Gate.xor
def band := Program.binary Gate.and
def inv : Code Limb Limb := .prim .complement
def rot (n : Nat) : Code Limb Limb := .prim (.rotate n)
def shr (n : Nat) : Code Limb Limb := .prim (.shift n)

def pick {n : Nat} (i : Fin n) : Code (axis n) Limb :=
  .ret (.ofFn fun _ => i)

def literal (I : Shape) (v : UInt64) : Code I Limb :=
  .let (.prim (.literal v.toNat)) (.ofFn Fin.elim0) (.ret (.right _ (.id _)))

def constants (I : Shape) : (n : Nat) → (Fin n → UInt64) → Code I (axis n)
  | 0,_ => .ret (.ofFn Fin.elim0)
  | n+1,f =>
    .let (literal I (f 0)) (.id I)
      (.let (constants I n (fun i => f i.succ)) (.left _ (.id I))
        (.ret (.ofFn (Fin.cases (.inl (.inr 0)) Sum.inr))))

def zip (n : Nat) : Code ((axis n).sum (axis n)) (prod (axis n) Pair) :=
  .ret (.ofFn fun (i,j) => match j with | .inl _ => .inl i | .inr _ => .inr i)

def each (n : Nat) (p : Code Pair Limb) : Code ((axis n).sum (axis n)) (axis n) :=
  zip n ≫ p.map n ≫ .ret (.ofFn fun i => (i,0))

def union : Code Pair Pair :=
  program (a,b) do
    let x ← xor (a,b)
    let y ← band (a,b)
    let z ← xor (x,y)
    return (z,z)

/-- Compare every word, returning one bit. -/
def equal (n : Nat) : Code ((axis n).sum (axis n)) Limb :=
  program words do
    let diffs ← each n xor words
    let xs ← (.ret (.ofFn fun (i,_) => i) : Code (axis n) (prod (axis n) Limb)) diffs
    let start ← literal _ 0 words
    let (diff,unused) ← Program.scan n union (start,xs)
    let result ← (.prim .isZero : Code Limb Limb) diff
    return result

def run {I O : Shape} (p : Code I O) (x : I.Pos → UInt64) := p.run eval (· != 0) x

theorem run_each (n : Nat) (p : Code Pair Limb) (x : Fin n ⊕ Fin n → UInt64) (i : Fin n) :
    run (each n p) x i = run p (Sum.elim (fun _ => x (.inl i)) (fun _ => x (.inr i))) 0 := by
  simp only [each, run, Program.run_seq, Program.run_ret, Program.feed, Function.comp_apply,
    Wiring.get_ofFn, zip]
  erw [Program.run_map p n _ i 0]
  apply congrArg (fun y => run p y 0)
  funext j
  cases j <;> simp

theorem union_eq (x y : UInt64) :
    run union (Sum.elim (fun _ => x) (fun _ => y)) ∘ Sum.inl = fun _ => x ||| y := by
  funext j
  simp only [union,run,Program.run_let,Program.run_ret,Program.inputs_pair,Program.inputs_left,
    Program.inputs_right,Program.inputs_id,Sum.elim_inl,Sum.elim_inr,Function.comp_apply]
  simp [band,xor,Program.binary,Program.run_seq,Program.run_prim,Program.run_ret,Program.feed,eval]
  apply UInt64.toBitVec_inj.mp
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  simp
  cases x.toBitVec.getLsbD i <;> cases y.toBitVec.getLsbD i <;> rfl

def total (n : Nat) (x : Fin n → UInt64) :=
  (List.ofFn x).foldl (· ||| ·) 0

theorem total_eq_zero (n : Nat) (x : Fin n → UInt64) :
    total n x = 0 ↔ ∀ i, x i = 0 := by
  have reduce (l : List UInt64) (s : UInt64) :
      l.foldl (· ||| ·) s = 0 ↔ s = 0 ∧ ∀ a ∈ l, a = 0 := by
    induction l generalizing s <;> simp [*,and_assoc]
  simp [total,reduce]

theorem reduce_eq (n : Nat) (x : Fin n → UInt64) :
    run (.scan n union) (Sum.elim (fun _ => 0) fun (i,_) => x i) ∘ Sum.inl =
      fun _ => total n x := by
  have h := Program.run_scan_foldl (eval := @eval) (test := (· != 0))
    union (fun s _ => s) (fun a _ => a) (· ||| ·) union_eq (List.ofFn x) 0
  have cast (k : Nat) (e : k = (List.ofFn x).length) :
      run (.scan k union) (Sum.elim (fun _ => 0) fun (i,_) => x (Fin.cast (e.trans List.length_ofFn) i)) ∘ Sum.inl =
      fun _ => total n x := by
    subst k
    simp only [List.get_eq_getElem,List.getElem_ofFn] at h
    exact h
  exact cast n List.length_ofFn.symm

open scoped Classical in
theorem equal_eq (n : Nat) (x y : Fin n → UInt64) :
    run (equal n) (Sum.elim x y) = fun _ => if x = y then 1 else 0 := by
  let d := fun i => x i ^^^ y i
  have difference : run (each n xor) (Sum.elim x y) = d := by
    funext i
    rw [run_each]
    simp [d,run,xor,Program.binary,Program.run_seq,Program.run_ret,Program.run_prim,Program.feed,eval]
  have zero : total n d = 0 ↔ x = y := by simp [total_eq_zero,d,funext_iff]
  have z : run (literal ((axis n).sum (axis n)) 0) (Sum.elim x y) = fun _ => 0 := by
    funext i
    simp [literal,run,Program.run_let,Program.run_ret,Program.run_prim,Program.feed,eval]
  unfold equal run
  erw [Program.run_let,Program.run_let,Program.run_let,Program.run_let,Program.run_let,Program.run_ret]
  erw [Program.inputs_right,Program.inputs_left,Program.inputs_id,Program.inputs_pair]
  simp only [Program.inputs_left,Program.inputs_right,Program.inputs_id,
    Sum.elim_inl,Sum.elim_inr]
  unfold run at difference z
  rw [difference,z]
  have eq := congrFun (reduce_eq n d) 0
  unfold run at eq
  erw [Function.comp_apply] at eq
  funext i
  simp [Shape.batch,Program.run_prim,eval,Program.run_ret,Program.feed]
  erw [eq]
  simp only [zero]

end Constructions.Common.Word64
