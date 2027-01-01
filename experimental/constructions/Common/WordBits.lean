module

public import constructions.Common.Word64
public import verity.circuits.Translation

@[expose] public section
set_option autoImplicit false
namespace Constructions.Common.Word64
open Verity.Circuit
open Shape (axis prod)
open scoped Program

def bit (b : Bool) : UInt64 := if b then 1 else 0

def boolean : ∀ {n}, BoolGate n → Code (axis n) Limb
  | _, .const b => .prim (.literal b.toNat)
  | _, .not => .prim .isZero
  | _, .and => .prim .and
  | _, .xor => .prim .xor

theorem boolean_eq {n : Nat} (g : BoolGate n) (x : Fin n → Bool) :
    run (boolean g) (bit ∘ x) 0 = bit (BoolGate.eval g x) := by
  cases g with
  | const b => cases b <;> rfl
  | not =>
    change (if bit (x 0) = 0 then 1 else 0 : UInt64) = bit (!x 0)
    cases x 0 <;> rfl
  | and =>
    change bit (x 0) &&& bit (x 1) = bit (x 0 && x 1)
    cases x 0 <;> cases x 1 <;> rfl
  | xor =>
    change bit (x 0) ^^^ bit (x 1) = bit (x 0 != x 1)
    cases x 0 <;> cases x 1 <;> rfl

theorem expand_boolean {I O : Shape} (p : Program BoolGate I O) (x : I.Pos → Bool) :
    run (p.expand @boolean) (bit ∘ x) = bit ∘ p.run @BoolGate.eval id x :=
  Program.expand_encode @boolean bit @BoolGate.eval @eval id (· != 0)
    (by intro b; cases b <;> rfl) (@boolean_eq) p x

theorem run_boolean_seq {I X O : Shape} (p : Program BoolGate I X) (q : Code X O)
    (x : I.Pos → Bool) :
    run (p.expand @boolean ≫ q) (bit ∘ x) = run q (bit ∘ p.run @BoolGate.eval id x) := by
  unfold run
  rw [Program.run_seq]
  exact congrArg (run q) (expand_boolean p x)

def guardBits {I : Shape} (check : Program BoolGate I Limb) (p : Code I Limb) : Code I Limb :=
  (check.expand @boolean).guardThen p

theorem guardBits_eq {I : Shape} (check : Program BoolGate I Limb) (p : Code I Limb)
    (x : I.Pos → Bool) :
    (run (guardBits check p) (bit ∘ x) 0 != 0) =
      (check.run @BoolGate.eval id x 0 && (run p (bit ∘ x) 0 != 0)) := by
  refine (Program.run_guardThen (eval := @eval) (test := (· != 0))
    (check.expand @boolean) p (bit ∘ x)).trans ?_
  change ((run (check.expand @boolean) (bit ∘ x) 0 != 0) && _) = _
  rw [expand_boolean, Function.comp_apply]
  cases check.run @BoolGate.eval id x 0 <;> rfl

def allChecks {I : Shape} {α : Type} (check : α → Code I Limb) : List α → Code I Limb
  | [] => literal I 1
  | i :: is => (check i).guardThen (allChecks check is)

theorem allChecks_eq {I : Shape} {α : Type} (check : α → Code I Limb) (is : List α)
    (x : I.Pos → UInt64) :
    (run (allChecks check is) x 0 != 0) = is.all (fun i => run (check i) x 0 != 0) := by
  induction is with
  | nil =>
    simp [allChecks, literal, run, Program.run_let, Program.run_ret, Program.run_prim, Program.feed, eval]
  | cons i is ih =>
    rw [allChecks, List.all_cons, ← ih]
    exact Program.run_guardThen (eval := @eval) (test := (· != 0)) _ _ _

def appendBit : Code Pair Pair :=
  program (acc,b) do
    let twice ← plus (acc,acc)
    let next ← plus (twice,b)
    return (next,b)

def packBits (n : Nat) : Code (axis n) Limb :=
  .let (literal _ 0) (.id _)
    (.let (Program.scan n appendBit)
      (.append (.right _ (.id _)) (.left _ (.ofFn fun (i,_) => i.rev)))
      (.ret (.right _ (.left _ (.id _)))))

theorem appendBit_eq (v : UInt64) (b : Bool) :
    run appendBit (Sum.elim (fun _ => v) (fun _ => bit b)) ∘ Sum.inl =
      fun _ => v + v + bit b := by
  funext i
  simp only [run, appendBit, Program.run_let, Program.run_ret, Program.inputs_left,
    Program.inputs_right, Program.inputs_id, Program.inputs_pair, Sum.elim_inl, Sum.elim_inr]
  simp [plus,Program.binary,Program.run_seq,Program.run_prim,Program.run_ret,Program.feed,eval]

theorem fold_bits (xs : List Bool) :
    xs.reverse.foldl (fun v b => v + v + bit b) 0 = (BitVec.ofBoolListLE xs).toNat.toUInt64 := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    rw [List.reverse_cons, List.foldl_append, ih, List.foldl_cons, List.foldl_nil,
      BitVec.ofBoolListLE, BitVec.toNat_concat, Nat.mul_two]
    cases x <;> simp [bit, Nat.toUInt64, UInt64.ofNat_add]

theorem packBits_eq (n : Nat) (x : Fin n → Bool) :
    run (packBits n) (bit ∘ x) 0 = (BitVec.ofBoolListLE (List.ofFn x)).toNat.toUInt64 := by
  have h := Program.run_scan_foldl (eval := @eval) (test := (· != 0)) appendBit
    (fun v _ => v) (fun b _ => bit b) (fun v b => v + v + bit b) appendBit_eq (List.ofFn x).reverse 0
  rw [fold_bits] at h
  have cast (k : Nat) (e : k = (List.ofFn x).reverse.length) :
      run (.scan k appendBit) (Sum.elim (fun _ => 0) fun (i,_) =>
        bit (x (i.rev.cast (e.trans (by simp))))) ∘ Sum.inl =
      fun _ => (BitVec.ofBoolListLE (List.ofFn x)).toNat.toUInt64 := by
    subst k
    simp only [List.get_eq_getElem,List.getElem_reverse,List.getElem_ofFn] at h
    rw [← h]
    unfold run
    congr 3
    funext i
    obtain ⟨i,j⟩ := i
    dsimp only
    congr 2
    apply Fin.ext
    simp [Fin.rev]
    omega
  have a := congrFun (cast n (by simp)) 0
  have z : run (literal (axis n) 0) (bit ∘ x) = fun _ => 0 := by
    funext i
    simp [literal,run,Program.run_let,Program.run_ret,Program.run_prim,Program.feed,eval]
  unfold run at z a
  unfold run packBits
  erw [Program.run_let,Program.run_let,Program.run_ret,
    Program.inputs_right,Program.inputs_left,Program.inputs_id,Program.inputs_pair]
  simp only [Program.inputs_left,Program.inputs_right,Program.inputs_id,
    Sum.elim_inl,Sum.elim_inr,z]
  unfold Program.feed
  rw [← a]
  erw [Function.comp_apply,Sum.elim_inr]
  congr 2
  funext i
  obtain ⟨i,j⟩ := i
  erw [Function.comp_apply,Wiring.get_ofFn]
  rfl

/-- Extract a masked part of either limb of a little-endian pair. -/
def slice (high : Bool) (offset : Nat) (mask : UInt64) : Code Pair Limb :=
  let source : Code Pair Limb := .ret (if high then .right _ (.id _) else .left _ (.id _))
  program words do
    let x ← source words
    let shifted ← shr offset x
    let m ← literal Limb mask x
    let result ← band (shifted,m)
    return result

theorem slice_eq (high : Bool) (offset : Nat) (mask lo hi : UInt64) :
    run (slice high offset mask) (Sum.elim (fun _ => lo) (fun _ => hi)) 0 =
      ((if high then hi else lo) >>> offset.toUInt64) &&& mask := by
  cases high <;>
    simp [slice,run,shr,literal,band,Program.binary,Program.run_let,Program.run_ret,
      Program.run_seq,Program.run_prim,Program.feed,eval]
  all_goals rfl

end Constructions.Common.Word64
