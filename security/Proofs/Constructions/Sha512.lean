module

public import Base.Hash
public import constructions.Common.Sha512

/-! The SHA-512 program agrees with the deployed compression function on
every block, including all 80 rounds and the final addition. Padding and
iteration over blocks are separate from this statement. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.Common.Sha512
open Verity.Circuit Word64
open Flock.Sha512 (rotr Regs sched)

def registers (s : Fin 8 → UInt64) : Regs := (s 0,s 1,s 2,s 3,s 4,s 5,s 6,s 7)

theorem sigma_eq (x : Limb.Pos → UInt64) (a b : Nat) (p : Code Limb Limb) :
    run (sigma a b p) x 0 =
      (rotr (x 0) a.toUInt64 ^^^ rotr (x 0) b.toUInt64 ^^^ run p x 0) := by
  simp only [sigma,run,Program.run_let,Program.run_ret,Program.inputs_pair,Program.inputs_left,
    Program.inputs_right,Program.inputs_id,Sum.elim_inl,Sum.elim_inr]
  simp [Word64.xor,rot,rotr,Program.binary,Program.run_seq,Program.run_prim,Program.run_ret,Program.feed,eval]

theorem choose_eq (x : (Limb.sum Pair).Pos → UInt64) :
    run choose x 0 = (x (.inl 0) &&& x (.inr (.inl 0)) ^^^ ~~~x (.inl 0) &&& x (.inr (.inr 0))) := by
  simp only [choose,run,Program.run_let,Program.run_ret,Program.inputs_pair,Program.inputs_left,
    Program.inputs_right,Program.inputs_id,Sum.elim_inl,Sum.elim_inr]
  simp [band,inv,Word64.xor,Program.binary,Program.run_seq,Program.run_prim,Program.run_ret,Program.feed,eval]

theorem majority_eq (x : (Limb.sum Pair).Pos → UInt64) :
    run majority x 0 = (x (.inl 0) &&& x (.inr (.inl 0)) ^^^ x (.inl 0) &&& x (.inr (.inr 0)) ^^^
      x (.inr (.inl 0)) &&& x (.inr (.inr 0))) := by
  simp only [majority,run,Program.run_let,Program.run_ret,Program.inputs_pair,Program.inputs_left,
    Program.inputs_right,Program.inputs_id,Sum.elim_inl,Sum.elim_inr]
  simp [band,Word64.xor,Program.binary,Program.run_seq,Program.run_prim,Program.run_ret,Program.feed,eval]

theorem add_eq (x : Pair.Pos → UInt64) (j : Fin 1) :
    run plus x j = x (.inl 0) + x (.inr 0) := by
  simp [run,plus,Program.binary,Program.run_seq,Program.run_prim,Program.run_ret,Program.feed,eval]

theorem extend_eq (x : Fin 16 → UInt64) (i : Fin 16) :
    run extend x i = if h : i.val+1 < 16 then x ⟨_,h⟩ else sched (x 0) (x 1) (x 9) (x 14) := by
  simp only [extend,run,Program.run_let,Program.run_ret,Program.inputs_pair,Program.inputs_left,
    Program.inputs_right,Program.inputs_id,Sum.elim_inl,Sum.elim_inr]
  simp [← run.eq_def,Program.feed]
  split
  · rfl
  · simp only [Sum.elim_inl,Sum.elim_inr,add_eq, sigma_eq]
    simp only [run,pick,shr,Program.run_prim,Program.run_ret,Program.feed,Function.comp_apply,Wiring.get_ofFn,eval]
    rfl

theorem round_eq (s : Fin 8 → UInt64) (i : Fin 80) (w : UInt64) :
    registers (run round (Sum.elim s (Sum.elim (fun _ => Flock.Sha512.k[i.val]!) (fun _ => w)))) =
      Flock.Sha512.round (registers s) i.val w := by
  simp only [registers,round,insert,run,Program.run_let,Program.run_ret,Program.inputs_pair,Program.inputs_left,
    Program.inputs_right,Program.inputs_id,Sum.elim_inl,Sum.elim_inr]
  simp [← run.eq_def,Program.feed]
  simp only [Sum.elim_inl,Sum.elim_inr,add_eq, choose_eq, majority_eq, sigma_eq]
  simp only [run,pick,rot,Program.run_prim,Program.run_ret,Program.feed,Function.comp_apply,Wiring.get_ofFn,eval]
  rfl

def keys (i : Fin 80) := Flock.Sha512.k[i.val]!

def shift (w : Fin 16 → UInt64) (i : Fin 16) :=
  if h : i.val+1 < 16 then w ⟨_,h⟩ else sched (w 0) (w 1) (w 9) (w 14)

def advance (s : Regs × (Fin 16 → UInt64)) (i : Fin 80) :=
  (Flock.Sha512.round s.1 i.val (s.2 0), shift s.2)

def observe (x : State.Pos → UInt64) :=
  (registers (x ∘ Sum.inl), x ∘ Sum.inr)

def tick (x : State.Pos → UInt64) (i : Fin 80) :=
  run step (Sum.elim x (fun _ => keys i)) ∘ Sum.inl

theorem tick_eq (x : State.Pos → UInt64) (i : Fin 80) :
    advance (observe x) i = observe (tick x i) := by
  simp only [observe,tick,step,run,Program.run_let,Program.run_ret,Program.inputs_pair,
    Program.inputs_left,Program.inputs_right,Program.inputs_id,Sum.elim_inl,Sum.elim_inr,
    Function.comp_def,advance]
  simp only [keys,pick,Program.run_ret,Program.feed,Function.comp_apply,Wiring.get_ofFn]
  apply Prod.ext
  · exact (round_eq (x ∘ Sum.inl) i (x (.inr 0))).symm
  · funext j
    exact (extend_eq (x ∘ Sum.inr) j).symm

theorem constants_eq {I : Shape} (x : I.Pos → UInt64) (n : Nat) (f : Fin n → UInt64) :
    run (constants I n f) x = f := by
  induction n with
  | zero => funext i; exact Fin.elim0 i
  | succ n ih =>
    funext i
    simp only [constants,run,Program.run_let,Program.run_ret,Program.inputs_left,Program.inputs_id,Sum.elim_inl]
    unfold run at ih
    erw [ih]
    cases i using Fin.cases <;>
      simp [literal,Program.run_let,Program.run_prim,Program.run_ret,Program.feed,eval]

def scanInput (x : State.Pos → UInt64) :
    (Shape.batch 80 State Limb).Pos → UInt64 :=
  Sum.elim x fun (i,_) => keys i

theorem scan_eq (x : State.Pos → UInt64) :
    observe (run (.scan 80 step) (scanInput x) ∘ Sum.inl) =
      (List.finRange 80).foldl advance (observe x) := by
  have h := Program.run_scan_foldl (eval := @eval) (test := (· != 0)) step
    id (fun i _ => keys i) tick (fun _ _ => rfl) (List.finRange 80) x
  have cast (m : Nat) (e : m = (List.finRange 80).length) :
      run (.scan m step) (Sum.elim x fun (i,_) => keys (Fin.cast (e.trans List.length_finRange) i)) ∘ Sum.inl =
      (List.finRange 80).foldl tick x := by
    subst m
    simp only [List.get_eq_getElem,List.getElem_finRange] at h
    exact h
  have scan : run (.scan 80 step) (scanInput x) ∘ Sum.inl = _ := cast 80 List.length_finRange.symm
  rw [scan,List.foldl_hom observe tick_eq]

def finalState (x : State.Pos → UInt64) (j : Fin 8) : UInt64 :=
  run (.scan 80 step) (scanInput x) (.inl (.inl j))

theorem plus_each (x y : Fin 8 → UInt64) (j : Fin 8) :
    run (each 8 plus) (Sum.elim x y) j = x j + y j := by
  rw [run_each,add_eq]
  rfl

theorem compress_add (s : Fin 8 → UInt64) (w : Fin 16 → UInt64) :
    run (compress keys) (Sum.elim s w) = fun j => s j + finalState (Sum.elim s w) j := by
  unfold compress run
  erw [Program.run_let,Program.run_let,Program.run_let,Program.run_let,Program.run_ret]
  simp only [Shape.batch,Program.inputs_pair,Program.inputs_left,Program.inputs_right,Program.inputs_id,
    Sum.elim_inl,Sum.elim_inr]
  have h := constants_eq (I := Digest) s 80 keys
  unfold run at h
  erw [h]
  funext j
  simp only [Program.run_ret,Program.feed,Function.comp_apply,Wiring.get_ofFn]
  exact plus_each s (finalState (Sum.elim s w)) j

theorem rounds_eq (s : Regs) (w : Fin 16 → UInt64) :
    ((List.finRange 80).foldl advance (s,w)).1 =
      Flock.Sha512.rounds s (w 0) (w 1) (w 2) (w 3) (w 4) (w 5) (w 6) (w 7)
        (w 8) (w 9) (w 10) (w 11) (w 12) (w 13) (w 14) (w 15) := by
  simp only [List.finRange_succ,List.finRange_zero,List.map_cons,List.map_nil]
  simp only [List.foldl_cons,List.foldl_nil,advance]
  have at0 (w : Fin 16 → UInt64) : shift w 0 = w 1 := rfl
  have at1 (w : Fin 16 → UInt64) : shift w 1 = w 2 := rfl
  have at2 (w : Fin 16 → UInt64) : shift w 2 = w 3 := rfl
  have at3 (w : Fin 16 → UInt64) : shift w 3 = w 4 := rfl
  have at4 (w : Fin 16 → UInt64) : shift w 4 = w 5 := rfl
  have at5 (w : Fin 16 → UInt64) : shift w 5 = w 6 := rfl
  have at6 (w : Fin 16 → UInt64) : shift w 6 = w 7 := rfl
  have at7 (w : Fin 16 → UInt64) : shift w 7 = w 8 := rfl
  have at8 (w : Fin 16 → UInt64) : shift w 8 = w 9 := rfl
  have at9 (w : Fin 16 → UInt64) : shift w 9 = w 10 := rfl
  have at10 (w : Fin 16 → UInt64) : shift w 10 = w 11 := rfl
  have at11 (w : Fin 16 → UInt64) : shift w 11 = w 12 := rfl
  have at12 (w : Fin 16 → UInt64) : shift w 12 = w 13 := rfl
  have at13 (w : Fin 16 → UInt64) : shift w 13 = w 14 := rfl
  have at14 (w : Fin 16 → UInt64) : shift w 14 = w 15 := rfl
  have at15 (w : Fin 16 → UInt64) : shift w 15 = sched (w 0) (w 1) (w 9) (w 14) := rfl
  simp only [at0,at1,at2,at3,at4,at5,at6,at7,at8,at9,at10,at11,at12,at13,at14,at15]
  unfold Flock.Sha512.rounds
  rfl

/-- Tie the complete scan to the deployed register computation. -/
theorem final_eq (s : Fin 8 → UInt64) (w : Fin 16 → UInt64) :
    registers (finalState (Sum.elim s w)) =
      Flock.Sha512.rounds (registers s) (w 0) (w 1) (w 2) (w 3) (w 4) (w 5) (w 6) (w 7)
        (w 8) (w 9) (w 10) (w 11) (w 12) (w 13) (w 14) (w 15) := by
  have h : observe (Sum.elim s w) = (registers s,w) := by
    simp only [observe,Sum.elim_comp_inl,Sum.elim_comp_inr]
  have scan := scan_eq (Sum.elim s w)
  rw [h] at scan
  have e := (congrArg Prod.fst scan).trans (rounds_eq (registers s) w)
  have same (y : (State.sum (Shape.prod (Shape.axis 80) Limb)).Pos → UInt64) :
      registers (fun i => y (.inl (.inl i))) = (observe (y ∘ Sum.inl)).1 := rfl
  exact (same (run (.scan 80 step) (scanInput (Sum.elim s w)))).trans e

def array (x : Fin 8 → UInt64) := #[x 0,x 1,x 2,x 3,x 4,x 5,x 6,x 7]

def addState (s : Fin 8 → UInt64) (r : Regs) :=
  #[s 0+r.1,s 1+r.2.1,s 2+r.2.2.1,s 3+r.2.2.2.1,s 4+r.2.2.2.2.1,s 5+r.2.2.2.2.2.1,
    s 6+r.2.2.2.2.2.2.1,s 7+r.2.2.2.2.2.2.2]

/-- For every starting state and input block, all eight output words
agree with the deployed compression, including the final addition. -/
theorem compress_eq (h : Array UInt64) (data : ByteArray) (off : Nat) :
    let s := fun i : Fin 8 => h[i.val]!
    let w := fun i : Fin 16 => Flock.Sha512.word data (off + 8 * i.val)
    array (run (compress keys) (Sum.elim s w)) = Flock.Sha512.compress h data off := by
  intro s w
  rw [Flock.Sha512.compress_eq_W,compress_add]
  have add (x y : Fin 8 → UInt64) :
      array (fun j => x j + y j) = addState x (registers y) := rfl
  rw [add,final_eq]
  have val (n : Nat) [NeZero n] (i : Nat) : (OfNat.ofNat i : Fin n).val = i % n := rfl
  simp -index only [s,w,Flock.Sha512.compressW,addState,registers,val,Nat.reduceMod]

end Constructions.Common.Sha512
