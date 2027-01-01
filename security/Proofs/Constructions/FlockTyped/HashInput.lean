module

public import Proofs.Constructions.FlockTyped.PathProgram
import Proofs.Flock.VBridge.RecOpen
import Proofs.Flock.VBridge.Algebra.ToVStar

/-! The inputs of the deployed leaf and node programs directly from parsed wires. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Common Verity.Circuit Word64
theorem row_words (r : List Word) (i : Fin r.length) (j : Fin 128) :
    Hm96.messageBit (Hm96.big (n := 2*r.length) (rowData r)) (128*i.val+j.val) =
      r[i.val] j := by
  rw [Hm96.messageBit_big _ _ _ (by omega), rowData, FlockVBridge.bitL_rowBytes,
    FlockVBridge.wbit_elem _ _ j.isLt, ← Flock.RecAlgebra.bit_eq_bitOf _ j.isLt]
  simp only [List.getD_eq_getElem?_getD, List.getElem?_map,
    List.getElem?_eq_getElem i.isLt, Option.map_some, Option.getD_some]
  exact packing_facts.bit_pack _ j

theorem row_item {n : Nat} {O : Shape} (p : Program BoolGate (Frame.buffer n) O)
    (m : Rounds.Message) (fit : m.length ≤ n) (r : List Word)
    (t : Rounds.Message) (ok : Format.words.read m = some (r,t))
    (i : Fin r.length) (j : Fin 128) :
    let reader := Frame.withFields 128 p
    Program.feed (Frame.item n 128 i.val O)
      (reader.run @BoolGate.eval id (Frame.delivered n m)) j =
        Hm96.messageBit (Hm96.big (n := 2*r.length) (rowData r)) (128*i.val+j.val) := by
  rw [Format.words_eq] at ok
  exact (congrFun (Format.item (repr := id) Format.word_read p m fit r t ok i.val r[i.val]
    (List.getElem?_eq_getElem i.isLt)) j).trans (row_words r i j).symm

open Verity

theorem salt_words {k : Nat} (s : List Bool) (len : s.length = 64*k) (j : Fin (64*k)) :
    Hm96.messageBit (Hm96.big (n := k) (saltOf s)) j.val = s[j.val]'(by omega) := by
  let b := Frame.padded (8*(8*k)) s
  obtain ⟨d,_,e⟩ := Option.map_eq_some_iff.mp (byte_wires (8*k) b)
  have eq : saltBits d.val = s := by
    refine List.ext_getElem (by rw [saltBits_length, d.property]; omega) ?_
    intro i _ hi
    have a := congrFun e ⟨i,by omega⟩
    have lt : i/8 < d.val.size := by rw [d.property]; omega
    simp only [saltBits, List.getElem_map, List.getElem_range, getElem!_pos d.val (i/8) lt]
    simpa only [b, Frame.padded, List.getElem?_eq_getElem hi, Option.getD_some,
      digestBits, Bits.ofBytes, Fin.val_cast] using! a
  have h := digest_words d j
  rw [e] at h
  rw [show saltOf s = d.val from eq ▸ saltOf_bits d.val]
  simpa only [b, Frame.padded, Fin.val_cast, List.getElem?_eq_getElem (show j.val < s.length by omega),
    Option.getD_some] using h

theorem salt_item {n k : Nat} {O : Shape} (p : Program BoolGate (Frame.buffer n) O)
    (m : Rounds.Message) (fit : m.length ≤ n) (s : List Bool)
    (t : Rounds.Message) (ok : Format.bits.read m = some (s,t))
    (len : s.length = 64*k) (j : Fin (64*k)) :
    let reader := Frame.withFields 1 p
    Program.feed (Frame.item n 1 j.val O)
      (reader.run @BoolGate.eval id (Frame.delivered n m)) 0 =
        Hm96.messageBit (Hm96.big (n := k) (saltOf s)) j.val := by
  have h : Codec.bit.OnWires (w := 1) (fun x _ => x) := by
    intro b
    simp only [Codec.bit, List.ofFn_succ, List.head?_cons, Option.map_some]
    exact congrArg some (funext fun i => congrArg b (Subsingleton.elim 0 i))
  have hj : j.val < s.length := by omega
  exact (congrFun (h.item p m fit s t ok j.val s[j.val] (List.getElem?_eq_getElem hj)) 0).trans
    (salt_words s len j).symm


variable {n : Nat} {O : Shape}

open scoped Program

def hashInputProgram (n k i : Nat) (O : Shape) : Code (Frame.fieldsOutput n O) (Shape.axis k) :=
  .ret (Frame.item n (64*k) i O) ≫ Hm96.hashProgram k

def hashInput (k i : Nat) (out : (Frame.fieldsOutput n O).Pos → Bool) : Fin k → UInt64 :=
  run (hashInputProgram n k i O) (Word64.bit ∘ out)

theorem hashInput_eq (k i : Nat) (out : (Frame.fieldsOutput n O).Pos → Bool) :
    hashInput (n := n) (O := O) k i out =
      Hm96.hashWords (Program.feed (Frame.item n (64*k) i O) out) := by
  unfold hashInput hashInputProgram Word64.run
  erw [Program.run_seq, Program.run_ret]
  exact Hm96.hashProgram_eq _

def readHashWords (p : Program BoolGate (Frame.buffer n) O) (w k i : Nat) :
    Code (Frame.buffer n) (Shape.axis k) :=
  (Frame.withFields w p).expand @boolean ≫ hashInputProgram n k i O

theorem readHashWords_eq (p : Program BoolGate (Frame.buffer n) O) (w k i : Nat)
    (x : (Frame.buffer n).Pos → Bool) :
    run (readHashWords p w k i) (Word64.bit ∘ x) = hashInput (n := n) (O := O) k i
      ((Frame.withFields w p).run @BoolGate.eval id x) := by
  unfold readHashWords Word64.run
  erw [Program.run_seq]
  exact congrArg (Word64.run (hashInputProgram n k i O)) (expand_boolean (Frame.withFields w p) x)

theorem hashInput_path (p : Program BoolGate (Frame.buffer n) O)
    (m : Rounds.Message) (fit : m.length ≤ n) (xs : List (ByteDigest 64))
    (t : Rounds.Message) (ok : (Format.fixedList digestCodec 512).read m = some (xs,t))
    (i : Nat) (x : ByteDigest 64) (atIndex : xs[i]? = some x) :
    let out := (Frame.withFields 512 p).run @BoolGate.eval id (Frame.delivered n m)
    hashInput (n := n) (O := O) 8 i out = Hm96.big x.val := by
  dsimp only
  rw [hashInput_eq]
  exact Hm96.hashWords_eq _ _ (path_item p m fit xs t ok i x atIndex)

theorem hashInput_row (p : Program BoolGate (Frame.buffer n) O)
    (m : Rounds.Message) (fit : m.length ≤ n) (r : List Word)
    (t : Rounds.Message) (ok : Format.words.read m = some (r,t)) :
    let out := (Frame.withFields 128 p).run @BoolGate.eval id (Frame.delivered n m)
    hashInput (n := n) (O := O) (2*r.length) 0 out = Hm96.big (rowData r) := by
  dsimp only
  rw [hashInput_eq]
  apply Hm96.hashWords_eq
  intro j
  have h := row_item p m fit r t ok ⟨j.val/128, by omega⟩ ⟨j.val%128,by omega⟩
  simpa only [Program.feed, Function.comp_apply, Frame.item, Wiring.get_ofFn,
    Nat.zero_mul, Nat.zero_add, show 128*(j.val/128)+j.val%128 = j.val by omega,
    show j.val/128*128+j.val%128 = j.val by omega] using h

theorem hashInput_salt {k : Nat} (p : Program BoolGate (Frame.buffer n) O)
    (m : Rounds.Message) (fit : m.length ≤ n) (s : List Bool)
    (t : Rounds.Message) (ok : Format.bits.read m = some (s,t)) (len : s.length = 64*k) :
    let out := (Frame.withFields 1 p).run @BoolGate.eval id (Frame.delivered n m)
    hashInput (n := n) (O := O) k 0 out = Hm96.big (saltOf s) := by
  dsimp only
  rw [hashInput_eq]
  apply Hm96.hashWords_eq
  intro j
  simpa only [Program.feed, Function.comp_apply, Frame.item, Wiring.get_ofFn,
    Nat.zero_mul, Nat.zero_add, Nat.mul_one, Nat.add_zero, Fin.val_zero] using
    salt_item p m fit s t ok len j

variable {a : Nat} {P : Shape}

def checkedRow (w : Nat) (row : (Frame.fieldsOutput n O).Pos → Bool)
    (salt : (Frame.fieldsOutput a P).Pos → Bool) :
    Option (((Shape.axis (2*w)).sum Hm96.Salt).Pos → UInt64) :=
  if Frame.runCheck (Frame.both (Frame.checkFields n O w) (Frame.checkFields a P 1536))
      (Sum.elim row salt) then
    some (Sum.elim (hashInput (n := n) (O := O) (2*w) 0 row)
      (hashInput (n := a) (O := P) 24 0 salt))
  else none

theorem checkedRow_eq (w : Nat) (p : Program BoolGate (Frame.buffer n) O)
    (q : Program BoolGate (Frame.buffer a) P)
    (m b : Rounds.Message) (fit : m.length ≤ n) (size : b.length ≤ a) :
    let x := (Frame.withFields 128 p).run @BoolGate.eval id (Frame.delivered n m)
    let y := (Frame.withFields 1 q).run @BoolGate.eval id (Frame.delivered a b)
    checkedRow (n := n) (O := O) (a := a) (P := P) w x y = do
      let (r,_) ← Format.words.read m
      let (s,_) ← Format.bits.read b
      guard (r.length = w ∧ s.length = 1536)
      return Sum.elim (Hm96.big (rowData r)) (Hm96.big (saltOf s)) := by
  dsimp only [checkedRow]
  erw [Frame.runCheck_both]
  simp only [Bool.and_eq_true, Frame.runCheck_eq, Frame.checkFields_eq, decide_eq_true_eq]
  rw [Format.suffix_word.fieldCount p m fit, Format.suffix_bit.fieldCount q b size,
    ← Format.words_eq, ← Format.bits_eq]
  cases hr : Format.words.read m with
  | none => simp
  | some pair =>
    obtain ⟨r,t⟩ := pair
    cases hs : Format.bits.read b with
    | none => simp
    | some pair =>
      obtain ⟨s,u⟩ := pair
      by_cases pass : r.length = w ∧ s.length = 1536
      · obtain ⟨rfl,len⟩ := pass
        rw [hashInput_row p m fit r t hr, hashInput_salt (k := 24) q b size s u hs len]
        simp [len]
      · simp [guard, pass]

def checkedLeaf (w : Nat) (row : (Frame.fieldsOutput n O).Pos → Bool)
    (salt : (Frame.fieldsOutput a P).Pos → Bool) : Option (Fin 8 → UInt64) :=
  (checkedRow (n := n) (O := O) (a := a) (P := P) w row salt).map
    (run (Hm96.leaf Hm96.parameters (2*w)))

theorem checkedLeaf_eq (w : Nat) (p : Program BoolGate (Frame.buffer n) O)
    (q : Program BoolGate (Frame.buffer a) P)
    (m b : Rounds.Message) (fit : m.length ≤ n) (size : b.length ≤ a) :
    let x := (Frame.withFields 128 p).run @BoolGate.eval id (Frame.delivered n m)
    let y := (Frame.withFields 1 q).run @BoolGate.eval id (Frame.delivered a b)
    checkedLeaf (n := n) (O := O) (a := a) (P := P) w x y = do
      let (r,_) ← Format.words.read m
      let (s,_) ← Format.bits.read b
      guard (r.length = w ∧ s.length = 1536)
      return Hm96.big (sizedLeaf r s).val := by
  dsimp only [checkedLeaf]
  rw [checkedRow_eq w p q m b fit size]
  cases Format.words.read m with
  | none => rfl
  | some pair =>
    obtain ⟨r,t⟩ := pair
    cases Format.bits.read b with
    | none => rfl
    | some pair =>
      obtain ⟨s,u⟩ := pair
      by_cases pass : r.length = w ∧ s.length = 1536
      · simp [guard, pass]
        exact (Hm96.leaf_words (2*w) (rowData r) (saltOf s)
          (by rw [rowData_size, pass.1]; omega) (by simp [saltOf, ByteArray.size, pass.2]))
      · simp [guard, pass]

end Constructions.FlockTyped.Deployed
