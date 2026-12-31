module

public import Base.Hash
public import constructions.Common.Sha512

/-! SHA-512 on whole big-endian words. For every byte array whose size
is a multiple of eight, the program gives the deployed digest. The proof
compares the compression, padding and scan over blocks separately. -/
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

/-! ## From the byte padding loop to padded words -/

open Flock.Sha512 (padOnto word get!_eq size_foldl_push)

theorem get_push (d : ByteArray) (a : UInt8) (i : Nat) (hi : i ≤ d.size) :
    (d.push a).get! i = if i < d.size then d.get! i else a := by
  rw [get!_eq,get!_eq,ByteArray.data_push]
  have lt : i < (d.data.push a).size := by simp; omega
  rw [getElem!_pos (d.data.push a) i lt]
  split
  · rename_i h
    rw [Array.getElem_push_lt (show i < d.data.size from h),getElem!_pos d.data i (show i < d.data.size from h)]
  · have e : i = d.data.size := by simp; omega
    subst i
    rw [Array.getElem_push_eq]

theorem get_fill (d : ByteArray) (f : Nat → UInt8) (i n : Nat) (hi : i < d.size + n) :
    ((List.range' 0 n).foldl (fun b j => b.push (f j)) d).get! i =
      if i < d.size then d.get! i else f (i-d.size) := by
  induction n with
  | zero =>
    simp only [Nat.add_zero] at hi
    simp [hi]
  | succ n ih =>
    rw [List.range'_1_concat,List.foldl_append,List.foldl_cons,List.foldl_nil,Nat.zero_add,get_push]
    · rw [size_foldl_push,List.length_range']
      by_cases h : i < d.size + n
      · rw [ite_eq_left h,ih h]
      · rw [ite_eq_right h,ite_eq_right (by omega),show i-d.size=n by omega]
    · rw [size_foldl_push,List.length_range']
      omega

theorem padded_size {n : Nat} (d : ByteArray) (len : d.size = 8*n) :
    (padOnto d d.size).size = 128 * blocks n := by
  rw [Flock.Sha512.padOnto_eq, size_foldl_push, size_foldl_push (fun _ => 0),
    ByteArray.size_push,List.length_range',List.length_range']
  unfold blocks
  omega

theorem padded_byte {n : Nat} (d : ByteArray) (len : d.size = 8*n) (j : Nat)
    (bound : j < 128 * blocks n) :
    (padOnto d d.size).get! j =
      if j < 8*n then d.get! j else if j = 8*n then 128
      else if j < 128*blocks n - 16 then 0
      else (((n * 64) >>> (8 * (128*blocks n - 1 - j))) % 256).toUInt8 := by
  have e : 8*n + 1 + (112 + 128 - (8*n + 1) % 128) % 128 = 128*blocks n - 16 := by
    unfold blocks
    omega
  have enough : 8*n + 8 ≤ 128*blocks n - 16 := by unfold blocks; omega
  rw [Flock.Sha512.padOnto_eq,get_fill]
  · rw [size_foldl_push (fun _ => 0),List.length_range',ByteArray.size_push,len,e]
    split
    · rw [get_fill _ (fun _ => 0)]
      · rw [ByteArray.size_push,len]
        split
        · rw [get_push _ _ _ (by omega),len]
          split <;> first | rfl | (rw [ite_eq_left (by omega)])
        · rw [ite_eq_right (by omega),ite_eq_right (by omega)]
      · rw [ByteArray.size_push,len,e]
        assumption
    · rw [ite_eq_right (by omega),ite_eq_right (by omega),
        show 15 - (j - (128 * blocks n - 16)) = 128 * blocks n - 1 - j by omega,
        show 8 * n * 8 = n * 64 by omega]
  · rw [size_foldl_push (fun _ => 0),List.length_range',ByteArray.size_push,len,e]
    omega

theorem pushByte (x : Nat) :
    ((x >>> 8).toUInt64 <<< 8 ||| (x % 256).toUInt8.toUInt64) = x.toUInt64 := by
  apply UInt64.toNat_inj.mp
  apply Nat.eq_of_testBit_eq
  intro i
  simp [UInt64.toNat_shiftLeft]
  simp only [show 256 = 2^8 by decide, show 18446744073709551616 = 2^64 by decide,
    Nat.testBit_mod_two_pow, Nat.testBit_shiftLeft, Nat.testBit_shiftRight]
  by_cases h : i < 8
  · simp [h, show i < 64 by omega] <;> omega
  · by_cases g : i < 64
    · simp [h,g,show i-8 < 64 by omega, show 8+(i-8) = i by omega] <;> omega
    · simp [h,g]

theorem word_of_length (d : ByteArray) (off x : Nat)
    (h : ∀ i < 8, d.get! (off+i) = ((x >>> (8 * (7-i))) % 256).toUInt8) :
    Flock.Sha512.word d off = x.toUInt64 := by
  let y := x % 2^64
  have get (i : Nat) (hi : i < 8) :
      d.get! (off+i) = ((y >>> (8 * (7-i))) % 256).toUInt8 := by
    rw [h i hi]
    congr 1
    apply Nat.eq_of_testBit_eq
    intro j
    simp only [show 256 = 2^8 by decide, Nat.testBit_mod_two_pow, Nat.testBit_shiftRight,y]
    by_cases lt : j < 8
    · simp [lt,show 8 * (7 - i) + j < 64 by omega]
    · simp [lt]
  have hi : (y >>> 64).toUInt64 = 0 := by
    rw [Nat.shiftRight_eq_div_pow, Nat.div_eq_of_lt (Nat.mod_lt x (by decide))]
    rfl
  have next (i : Nat) :
      ((y >>> (i+8)).toUInt64 <<< 8 ||| ((y >>> i) % 256).toUInt8.toUInt64) = (y >>> i).toUInt64 := by
    rw [Nat.shiftRight_add, pushByte]
  unfold Flock.Sha512.word
  rw [get 0 (by decide), get 1 (by decide), get 2 (by decide), get 3 (by decide),
      get 4 (by decide), get 5 (by decide), get 6 (by decide), get 7 (by decide)]
  have first := next 56
  rw [show 56+8=64 by rfl,hi] at first
  simp only [Nat.reduceSub,Nat.reduceMul]
  rw [first, next 48, next 40, next 32, next 24, next 16, next 8, next 0, Nat.shiftRight_zero]
  apply UInt64.toNat_inj.mp
  simp [y]

/-- Every padded word, including both halves of the bit count. -/
theorem padded_word {n : Nat} (d : ByteArray) (len : d.size = 8*n) (j : Nat)
    (bound : j < 16*blocks n) :
    word (padOnto d d.size) (8*j) =
      if j < n then word d (8*j) else if j = n then 0x8000000000000000
      else if j+2 = 16*blocks n then ((n * 64) >>> 64).toUInt64
      else if j+1 = 16*blocks n then (n * 64).toUInt64 else 0 := by
  have enough : n + 3 ≤ 16*blocks n := by unfold blocks; omega
  split
  · apply Flock.Sha512.word_congr
    intro i hi
    rw [padded_byte d len _ (by omega), ite_eq_left (by omega)]
  split
  · subst j
    have h (i : Nat) (hi : i < 8) :
        (padOnto d d.size).get! (8*n+i) = if i = 0 then 128 else 0 := by
      rw [padded_byte d len _ (by omega),ite_eq_right (by omega),ite_eq_left (show 8*n+i < 128*blocks n-16 by omega)]
      simp
    unfold word
    rw [h 0 (by decide), h 1 (by decide), h 2 (by decide), h 3 (by decide),
        h 4 (by decide), h 5 (by decide), h 6 (by decide), h 7 (by decide)]
    rfl
  split
  · apply word_of_length
    intro i hi
    rw [padded_byte d len _ (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega),
      ← Nat.shiftRight_add,show 8 * (128 * blocks n - 1 - (8*j+i)) = 64 + 8 * (7-i) by omega]
  split
  · apply word_of_length
    intro i hi
    rw [padded_byte d len _ (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega),
      show 128 * blocks n - 1 - (8*j+i) = 7 - i by omega]
  · apply word_of_length _ _ 0
    intro i hi
    rw [padded_byte d len _ (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_left (by omega)]
    simp

/-! ## Iteration over blocks -/

def wordsAt (data : ByteArray) (off : Nat) (i : Fin 16) :=
  Flock.Sha512.word data (off + 8 * i.val)

theorem array_words (s : Fin 8 → UInt64) : (fun i : Fin 8 => (array s)[i.val]!) = s := by
  funext i
  match i with
  | ⟨0,_⟩ | ⟨1,_⟩ | ⟨2,_⟩ | ⟨3,_⟩ | ⟨4,_⟩ | ⟨5,_⟩ | ⟨6,_⟩ | ⟨7,_⟩ => rfl

theorem compress_state (s : Fin 8 → UInt64) (data : ByteArray) (off : Nat) :
    array (run (compress keys) (Sum.elim s (wordsAt data off))) =
      Flock.Sha512.compress (array s) data off := by
  have h := compress_eq (array s) data off
  dsimp only at h
  rw [array_words] at h
  exact h

def stream (data : ByteArray) (n : Nat) (p : Fin n × Fin 16) :=
  wordsAt data (128 * p.1.val) p.2

/-- The scan uses each block once, in order, from the supplied state. -/
theorem blocks_eq (data : ByteArray) (n : Nat) (s : Fin 8 → UInt64) :
    array (run (.scan n (absorb keys)) (Sum.elim s (stream data n)) ∘ Sum.inl) =
      Flock.Sha512.blocks (array s) data 0 n := by
  let item := fun i => wordsAt data (128 * i)
  let f := fun x i => run (compress keys) (Sum.elim x (item i))
  have body (x : Fin 8 → UInt64) (b : Nat) :
      run (absorb keys) (Sum.elim x (item b)) ∘ Sum.inl = f x b := by
    simp only [absorb,run,Program.run_let,Program.run_ret,Program.inputs_pair,Program.inputs_left,
      Program.inputs_right,Program.inputs_id,Sum.elim_comp_inl,Sum.elim_inl,Sum.elim_inr,f]
  have h := Program.run_scan_foldl (eval := @eval) (test := (· != 0)) (absorb keys)
    id item f body (List.range' 0 n) s
  have cast (m : Nat) (e : m = (List.range' 0 n).length) :
      run (.scan m (absorb keys)) (Sum.elim s (stream data m)) ∘ Sum.inl =
        (List.range' 0 n).foldl f s := by
    subst m
    simp only [List.get_eq_getElem,List.getElem_range',Nat.zero_add,Nat.one_mul] at h
    exact h
  have step (x : Fin 8 → UInt64) (b : Nat) :
      Flock.Sha512.compress (array x) data (128 * b) = array (f x b) :=
    (compress_state x data (128 * b)).symm
  rw [cast _ List.length_range'.symm,← List.foldl_hom (g₂ := fun a i => Flock.Sha512.compress a data (128 * i)) array step, Flock.Sha512.foldl_blocks]

theorem pad_eq {n : Nat} (d : ByteArray) (len : d.size = 8*n) :
    run (pad n) (fun i : Fin n => word d (8 * i.val)) = stream (padOnto d d.size) (blocks n) := by
  simp only [pad, run, Program.run_let, Program.run_ret,Program.feed]
  simp only [← run.eq_def, constants_eq]
  funext p
  obtain ⟨b,i⟩ := p
  simp only [Function.comp_apply,Wiring.get_ofFn,stream,wordsAt]
  rw [show 128*b.val+8*i.val = 8*(b.val*16+i.val) by omega, padded_word d len _ (by omega)]
  repeat' first | rfl | split

def initial (i : Fin 8) := Flock.Sha512.iv[i.val]!

/-- Agreement with the deployed SHA-512 digest for every input supported by
the program. This includes the empty message and the extra padding block
when fewer than three words remain. -/
theorem hash_eq {n : Nat} (d : ByteArray) (len : d.size = 8*n) :
    Flock.Sha512.digestOf (array (run (hash keys initial n) (fun i : Fin n => word d (8 * i.val)))) = Flock.Sha512.hash d := by
  rw [Flock.Sha512.hash_eq_blocks,padded_size d len, Nat.mul_div_cancel_left _ (by decide)]
  unfold hash run
  erw [Program.run_let,Program.run_let,Program.run_let,Program.run_ret]
  simp only [Shape.batch,Program.inputs_pair,Program.inputs_left,Program.inputs_right,Program.inputs_id,
    Sum.elim_inl,Sum.elim_inr]
  simp only [← run.eq_def, constants_eq,pad_eq d len]
  have e := blocks_eq (padOnto d d.size) (blocks n) initial
  exact congrArg Flock.Sha512.digestOf e

/-- Read an arbitrary record of SHA words in serialization order. -/
def record (I : Shape) (d : ByteArray) (i : I.Pos) := word d (8*(I.order.index i).val)

theorem record_append (I J : Shape) (x y : ByteArray) (hx : x.size = 8*I.width) :
    record (I.sum J) (x ++ y) = Sum.elim (record I x) (record J y) := by
  funext t
  cases t with
  | inl j =>
    let i := (I.order.index j).val
    have bound : i < I.width := (I.order.index j).isLt
    change word (x ++ y) (8*i) = word x (8*i)
    have get (b : Nat) (hb : b < 8) : (x ++ y).get! (8*i+b) = x.get! (8*i+b) :=
      Flock.Sha512.get!_append_left _ _ _ (by omega)
    unfold word
    rw [get 0 (by decide),get 1 (by decide),get 2 (by decide),get 3 (by decide),
      get 4 (by decide),get 5 (by decide),get 6 (by decide),get 7 (by decide)]
  | inr j =>
    let i := (J.order.index j).val
    change word (x ++ y) (8*(I.width+i)) = word y (8*i)
    have get (b : Nat) : (x ++ y).get! (8*(I.width+i)+b) = y.get! (8*i+b) := by
      rw [show 8*(I.width+i)+b = x.size + (8*i+b) by omega,Flock.Sha512.get!_append_right]
    simp only [word,get]

theorem flatten_record (I : Shape) (n : Nat) (h : I.width = (Shape.axis n).width) (d : ByteArray) :
    Program.feed (Wiring.reshape I (Shape.axis n) h) (record I d) = fun j : Fin n => word d (8*j.val) := by
  funext j
  simp only [Program.feed,Function.comp_apply,record,Wiring.index_reshape]
  rfl

theorem pairWords (x y : ByteArray) (hx : x.size = 64) :
    Program.feed (Wiring.reshape (Digest.sum Digest) Block (by decide))
      (Sum.elim (fun i : Fin 8 => word x (8*i.val)) (fun i : Fin 8 => word y (8*i.val))) =
        fun i : Fin 16 => word (x ++ y) (8*i.val) := by
  have h := flatten_record (Digest.sum Digest) 16 (by decide) (x ++ y)
  rw [record_append Digest Digest x y hx] at h
  exact h

/-- Concatenating two digests is just wiring. No serialization of the
intermediate digest bytes is needed between tree levels. -/
theorem node_eq (x y : ByteArray) (hx : x.size = 64) (hy : y.size = 64) :
    Flock.Sha512.digestOf (array (run (node keys initial)
      (Sum.elim (fun i : Fin 8 => word x (8*i.val)) (fun i : Fin 8 => word y (8*i.val))))) =
      Flock.Sha512.hash (x ++ y) := by
  simp only [node, run, Program.run_seq, Program.run_ret, pairWords x y hx]
  exact hash_eq (n := 16) (x ++ y) (by simp [hx,hy])

theorem digest_word (s : Fin 8 → UInt64) (j : Fin 8) :
    word (Flock.Sha512.digestOf (array s)) (8*j.val) = s j := by
  have step : word (Flock.Sha512.digestOf (array s)) (8*j.val) = (s j).toNat.toUInt64 := by
    apply word_of_length
    intro i hi
    have h : 8*j.val+i < 64 := by omega
    have a : (array s)[j.val]! = s j := congrFun (array_words s) j
    rw [Flock.Sha512.get!_eq,Flock.Sha512.digestOf]
    rw [getElem!_pos _ (8*j.val+i) (by simpa using h), Array.getElem_ofFn]
    simp only [show (8*j.val+i)/8=j.val by omega,show (8*j.val+i)%8=i by omega,a]
    apply UInt8.toNat_inj.mp
    simp [UInt64.toNat_shiftRight]
    rw [Nat.mod_eq_of_lt (show 8*(7-i)<64 by omega)]
  simpa using step

/-- The output words can be fed directly to the next node. -/
theorem node_words (x y : ByteArray) (hx : x.size = 64) (hy : y.size = 64) :
    run (node keys initial) (Sum.elim (fun i : Fin 8 => word x (8*i.val))
      (fun i : Fin 8 => word y (8*i.val))) =
    fun i : Fin 8 => word (Flock.Sha512.hash (x ++ y)) (8*i.val) := by
  funext i
  rw [← node_eq x y hx hy,digest_word]

def byteAt (x : UInt64) (k : Nat) := (x >>> (8*k).toUInt64).toUInt8

theorem byteAt_push (x : UInt64) (b : UInt8) (k : Nat) (hk : k < 8) :
    byteAt (x <<< 8 ||| b.toUInt64) k = if k = 0 then b else byteAt x (k-1) := by
  apply UInt8.toNat_inj.mp
  apply Nat.eq_of_testBit_eq
  intro i
  by_cases hi : i < 8
  · have h : 8*k+i < 64 := by omega
    have small : 8*(k-1) < 64 := by omega
    split <;> simp [byteAt,UInt64.toNat_shiftRight,UInt64.toNat_shiftLeft]
    all_goals
      simp only [show 256 = 2^8 by decide, show 18446744073709551616 = 2^64 by decide,
        Nat.testBit_mod_two_pow,Nat.testBit_shiftRight,Nat.testBit_shiftLeft,Nat.testBit_or,
        Nat.mod_eq_of_lt (show 8*k < 64 by omega),Nat.mod_eq_of_lt small,h,hi,decide_true,Bool.true_and]
    · subst k
      simp [Nat.not_le.mpr hi]
    · have high : b.toNat.testBit (8*k+i) = false :=
        Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le b.toNat_lt (Nat.pow_le_pow_right (by decide) (show 8 ≤ 8*k+i by omega)))
      simp [high,show 8 ≤ 8*k+i by omega,show 8*k+i-8 = 8*(k-1)+i by omega]
  · have zero (v : UInt8) : v.toNat.testBit i = false :=
      Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le v.toNat_lt (Nat.pow_le_pow_right (by decide) (show 8 ≤ i by omega)))
    rw [zero,zero]

theorem word_byte (d : ByteArray) (off : Nat) (j : Fin 8) :
    byteAt (word d off) (7-j.val) = d.get! (off+j.val) := by
  have low (b : UInt8) : byteAt b.toUInt64 0 = b := by simp [byteAt]
  unfold word
  match j with
  | ⟨0,_⟩ | ⟨1,_⟩ | ⟨2,_⟩ | ⟨3,_⟩ | ⟨4,_⟩ | ⟨5,_⟩ | ⟨6,_⟩ | ⟨7,_⟩ =>
    simp (disch := decide) [byteAt_push,low]

/-- The circuit representation distinguishes all fixed-width byte strings. -/
theorem words_injective {n : Nat} (x y : ByteArray) (hx : x.size = 8*n) (hy : y.size = 8*n)
    (e : (fun i : Fin n => word x (8*i.val)) = (fun i => word y (8*i.val))) : x = y := by
  have eq : x.data = y.data := by
    apply Array.ext (by simp [hx,hy])
    intro i hi hj
    have hi' : i < 8*n := by simpa [hx] using hi
    let j : Fin n := ⟨i/8,by omega⟩
    let k : Fin 8 := ⟨i%8,by omega⟩
    have a : word x (8*j.val) = word y (8*j.val) := congrFun e j
    have h := congrArg (fun t => byteAt t (7-k.val)) a
    rw [word_byte,word_byte,show 8*j.val+k.val=i by exact Nat.div_add_mod i 8,
      Flock.Sha512.get!_eq,Flock.Sha512.get!_eq,getElem!_pos x.data i hi,getElem!_pos y.data i hj] at h
    exact h
  cases x; cases y; cases eq; rfl

theorem short_hash (x : ByteArray) (h : x.size < 112) :
    Flock.Sha512.digestOf (array (run (compress keys)
      (Sum.elim initial (wordsAt (Flock.Sha512.padOnto x x.size) 0)))) = Flock.Sha512.hash x := by
  have len : (Flock.Sha512.padOnto x x.size).size = 128 := by
    rw [Flock.Sha512.padOnto_eq,Flock.Sha512.size_foldl_push,Flock.Sha512.size_foldl_push (fun _ => 0),
      ByteArray.size_push,List.length_range',List.length_range']
    omega
  rw [Flock.Sha512.hash_eq_blocks,len,compress_state]
  rfl

end Constructions.Common.Sha512
