module

public import verity.protocols.Message
public import verity.circuits.Combinators
public import verity.circuits.Serialization

/-! A unary length ends at the first zero. A scan marks the leading ones
and reports whether the delimiter is missing. The same circuit handles
a whole reply and a list followed by other fields. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Frame
open Verity Verity.Circuit Rounds
open Shape (axis batch)
open scoped Program

local notation "Bit" => (axis 1)

def step : Program BoolGate ((Bit).sum Bit) ((Bit).sum Bit) :=
  program (live, b) do
    let keep ← Program.binary BoolGate.and (live, b)
    return (keep, keep)

def header (n : Nat) : Program BoolGate (batch n Bit Bit) (batch n Bit Bit) :=
  Program.scan n step

/-- The first output signals an unterminated header. The others form
the unary count, padded with zeros through the end of the input. -/
def scanFrom (live : Fin 1 → Bool) (m : Message) : Bool × Message :=
  let out := (header m.length).run @BoolGate.eval id
    (Sum.elim live fun (i,_) => m.get i)
  (out (.inl 0), List.ofFn fun i => out (.inr (i,0)))

def marks (live : Bool) := scanFrom (fun _ => live)

theorem marks_cons (live b : Bool) (m : Message) :
    marks live (b :: m) =
      let tail := marks (live && b) m
      (tail.1, (live && b) :: tail.2) := by
  have body : step.run @BoolGate.eval id (Sum.elim (fun _ => live) fun _ => b) =
      fun _ => live && b := by
    funext i
    cases i <;> simp only [step, Program.run_let, Program.run_ret, Program.inputs_pair,
      Program.inputs_left, Program.inputs_right, Program.inputs_id] <;>
      simp [Program.binary, Program.run_seq, Program.run_ret, Program.feed, Program.run_prim, BoolGate.eval]
  let first := step.run @BoolGate.eval id (Sum.elim (fun _ => live) fun _ => b)
  let tail := scanFrom (first ∘ Sum.inl) m
  unfold marks scanFrom
  simp only [List.length_cons, List.ofFn_succ]
  change (tail.1, first (.inr 0) :: tail.2) = _
  unfold tail first
  rw [body]
  rfl

private theorem closed (m : Message) :
    (marks false m).1 = false ∧ (marks false m).2.count true = 0 := by
  induction m with
  | nil => decide
  | cons b m ih => simp [marks_cons, ih]

/-! A prefix of c ones has bit 2^k - 1 set exactly when c ≥ 2^k.
Read that digit and, if set, skip 2^k positions in both the mask and
the message. The remaining count fits in k bits. -/

abbrev buffer (n : Nat) := (Bit).sum ((axis n).sum (axis n))

def result (n : Nat) : Nat → Shape
  | 0 => axis n
  | k + 1 => (Bit).sum (result n k)

variable {n : Nat}

/-- The first wire is zero for every terminated header. -/
def source (side : Fin n → (buffer n).Pos) (i : Nat) : (buffer n).Pos :=
  if h : i < n then side ⟨i,h⟩ else .inl 0

def flag (i : Fin n) : (buffer n).Pos := .inr (.inl i)
def raw (i : Fin n) : (buffer n).Pos := .inr (.inr i)

def shift (n d : Nat) : Wiring (buffer n) (buffer n) :=
  .ofFn (Sum.elim Sum.inl (Sum.elim (fun i => source flag (d + i.val))
    (fun i => source raw (d + i.val))))

def probe (n k : Nat) : (buffer n).Pos := source flag (2 ^ k - 1)

def locate (n : Nat) : (k : Nat) → Program BoolGate (buffer n) (result n k)
  | 0 => .ret (.ofFn fun i : Fin n => source raw (1 + i.val))
  | k + 1 =>
    let move := Program.branch (probe n k) (.ret (shift n (2 ^ k))) (.ret (.id _))
    .let (move ≫ locate n k) (.id _) (.ret (.append
      (.ofFn fun _ => .inl (probe n k)) (.right _ (.id _))))

def unpack (n : Nat) : (k : Nat) → ((result n k).Pos → Bool) → Nat × Bits n
  | 0, out => (0,out)
  | k + 1, out =>
    let (count, data) := unpack n k (out ∘ Sum.inr)
    ((if out (.inl 0) then 2 ^ k else 0) + count, data)

def padded (n : Nat) (m : Message) : Bits n := fun i => m[i.val]?.getD false

def input (n c : Nat) (m : Message) : (buffer n).Pos → Bool :=
  Sum.elim (fun _ => false) (Sum.elim (fun i => decide (i.val < c)) (padded n m))

private theorem flag_eq (c : Nat) (m : Message) (fit : c ≤ n) (i : Nat) :
    input n c m (source flag i) = decide (i < c) := by
  unfold source
  by_cases h : i < n
  · rw [dite_eq_left h]; rfl
  rw [dite_eq_right h]
  simp [input, show ¬ i < c by omega]

private theorem raw_eq (c : Nat) (m : Message) (fit : m.length ≤ n) (i : Nat) :
    input n c m (source raw i) = m[i]?.getD false := by
  unfold source
  by_cases h : i < n
  · rw [dite_eq_left h]; rfl
  rw [dite_eq_right h]
  simp [input, List.getElem?_eq_none (by omega : m.length ≤ i)]

theorem shift_eq (c d : Nat) (m : Message) (fit : c ≤ n) (size : m.length ≤ n) :
    Program.feed (shift n d) (input n c m) = input n (c - d) (m.drop d) := by
  funext i
  simp only [Program.feed, Function.comp_apply, shift]
  erw [Wiring.get_ofFn]
  match i with
  | .inl _ => rfl
  | .inr (.inl i) =>
    rw [Sum.elim_inr, Sum.elim_inl, flag_eq c m fit]
    simp [input, show (d + i.val < c) ↔ i.val < c - d by omega]
  | .inr (.inr i) =>
    rw [Sum.elim_inr, Sum.elim_inr, raw_eq c m size]
    simp [input, padded, List.getElem?_drop]

theorem locate_eq (k c : Nat) (m : Message) (fit : c ≤ n) (size : m.length ≤ n)
    (bound : c < 2 ^ k) :
    unpack n k ((locate n k).run @BoolGate.eval id (input n c m)) =
      (c, padded n (m.drop (c + 1))) := by
  induction k generalizing c m with
  | zero =>
    have : c = 0 := by simp at bound; exact bound
    subst c
    rw [locate, Program.run_ret]
    refine Prod.ext rfl ?_
    funext i
    change input n 0 m ((Wiring.ofFn (I := buffer n) (O := axis n)
      fun j => source raw (1 + j.val)).get i) = _
    erw [Wiring.get_ofFn, raw_eq _ _ size]
    simp [padded, Nat.add_comm]
  | succ k ih =>
    rw [Nat.pow_succ] at bound
    have test : input n c m (probe n k) = decide (2 ^ k ≤ c) := by
      unfold probe
      rw [flag_eq _ _ fit]
      have := Nat.two_pow_pos k
      simp [show 2 ^ k - 1 < c ↔ 2 ^ k ≤ c by omega]
    erw [locate, Program.run_let, Program.inputs_id, Program.run_ret, Program.inputs_pair,
      Program.inputs_right, Program.inputs_id, Program.run_seq, Program.run_branch]
    simp only [unpack, Program.feed, Function.comp_def, Wiring.get_ofFn,
      Sum.elim_inl, Sum.elim_inr, test, id_eq]
    by_cases h : 2 ^ k ≤ c
    · simp only [h, decide_true, ↓reduceIte, Program.run_ret, shift_eq c _ m fit size]
      erw [ih (c - 2 ^ k) (m.drop (2 ^ k)) (by omega) (by simp; omega) (by omega)]
      simp only [List.drop_drop]
      rw [show 2 ^ k + (c - 2 ^ k + 1) = c + 1 by omega, Nat.add_sub_of_le h]
    · simp only [h, decide_false, Bool.false_eq_true, ↓reduceIte, Program.run_ret, Program.inputs_id,
        Nat.zero_add]
      exact ih c m fit size (by omega)

abbrev stream (n : Nat) := batch n Bit Bit

def join (n : Nat) : Wiring ((stream n).sum (stream n)) (buffer n) :=
  .ofFn (Sum.elim (fun i => .inr (.inl i)) (Sum.elim
    (fun i => .inr (.inr (i,0))) (fun i => .inl (.inr (i,0)))))

/-- First port set to true, followed by the message. Outputs are a
missing-delimiter flag, a binary length and the left-aligned suffix. -/
def parse (n : Nat) : Program BoolGate (stream n) ((Bit).sum (result n (n.log2 + 1))) :=
  .let (header n) (.id _) <|
    .let (locate n (n.log2 + 1)) (join n) <|
      .ret (.append (.ofFn fun i => .inl (.inr (.inl i))) (.right _ (.id _)))

def wires (m : Message) : (stream m.length).Pos → Bool :=
  Sum.elim (fun _ => true) fun (i,_) => m.get i

private theorem mask_bit (m : Message) (live : Bool) (i : Nat) :
    let bits := (marks live m).2
    bits[i]?.getD false = decide (i < bits.count true) := by
  induction m generalizing live i with
  | nil => simp [marks, scanFrom]
  | cons b m ih =>
    dsimp only
    rw [marks_cons]
    cases i with
    | zero =>
      cases e : live && b <;> simp [(closed m).2]
    | succ i =>
      cases e : live && b
      · simpa [(closed m).2] using ih false i
      · simpa using ih true i

private theorem join_eq (m : Message) (ok : (marks true m).1 = false) :
    Program.feed (join m.length)
      (Sum.elim (wires m) ((header m.length).run @BoolGate.eval id (wires m))) =
      input m.length ((marks true m).2.count true) m := by
  funext i
  unfold Program.feed join
  erw [Function.comp_apply, Wiring.get_ofFn]
  match i with
  | .inl i =>
    have hi : i = (0 : Fin 1) := Subsingleton.elim _ _
    subst i
    exact ok
  | .inr (.inl i) =>
    have b := mask_bit m true i.val
    dsimp only [marks, scanFrom] at b
    rw [List.getElem?_ofFn, dite_eq_left i.isLt] at b
    exact b
  | .inr (.inr i) =>
    simp [input, wires, padded, i.isLt]
    rfl

private theorem take_padded (m : Message) (fit : m.length ≤ n) :
    (List.ofFn (padded n m)).take m.length = m := by
  apply List.ext_getElem
  · simp [Nat.min_eq_left fit]
  · intro i h j
    simp [padded, j]

def read (m : Message) : Option (Nat × Message) :=
  let out := (parse m.length).run @BoolGate.eval id (wires m)
  if out (.inl 0) then none else
    let (c, data) := unpack m.length (m.length.log2 + 1) (out ∘ Sum.inr)
    some (c, (List.ofFn data).take (m.length - (c + 1)))

theorem read_eq (m : Message) :
    read m = if (marks true m).1 then none else
      let c := (marks true m).2.count true
      some (c, m.drop (c + 1)) := by
  unfold read parse
  erw [Program.run_let, Program.inputs_id, Program.run_let, Program.run_ret, Program.inputs_pair,
    Program.inputs_right, Program.inputs_id]
  let h := (header m.length).run @BoolGate.eval id (wires m)
  let x := Program.feed (join m.length) (Sum.elim (wires m) h)
  let y := (locate m.length (m.length.log2 + 1)).run @BoolGate.eval id x
  have head : Program.feed (Wiring.ofFn (I := ((stream m.length).sum (stream m.length)).sum
      (result m.length (m.length.log2 + 1))) (O := Bit) fun i => .inl (.inr (.inl i)))
      (Sum.elim (Sum.elim (wires m) h) y) 0 = (marks true m).1 := by
    unfold Program.feed
    erw [Function.comp_apply, Wiring.get_ofFn]
    rfl
  dsimp only
  erw [Sum.elim_inl, head]
  cases ok : (marks true m).1 with
  | true => rfl
  | false =>
    have fit : (marks true m).2.count true ≤ m.length := by
      have len : (marks true m).2.length = m.length := by simp [marks, scanFrom]
      exact Nat.le_trans (List.count_le_length ..) (Nat.le_of_eq len)
    have run := locate_eq (m.length.log2 + 1) _ m fit (Nat.le_refl _)
      (Nat.lt_of_le_of_lt fit Nat.lt_log2_self)
    have eq : x = _ := join_eq m ok
    rw [← eq] at run
    erw [run]
    have trim := take_padded (m.drop ((marks true m).2.count true + 1))
      (n := m.length) (by simp)
    rw [List.length_drop] at trim
    simp only [trim]

theorem read_nil : read [] = none := by rfl

theorem read_stop (m : Message) : read (false :: m) = some (0, m) := by
  simp [read_eq, marks_cons, (closed m).1, (closed m).2]

theorem read_more (m : Message) :
    read (true :: m) = (read m).map fun (n, rest) => (n + 1, rest) := by
  simp only [read_eq, marks_cons, Bool.true_and, List.count_cons_self, List.drop_succ_cons]
  split <;> rfl

/-! For field reads the mask marks the delivered bits. The same shift
advances both data and mask, so padding can never extend the message. -/

abbrev fieldOutput (n w : Nat) := (Bit).sum ((axis w).sum (buffer n))

def field (n w : Nat) : Program BoolGate (buffer n) (fieldOutput n w) :=
  let parts (w : Nat) := (Wiring.ofFn (I := buffer n) (O := axis w) fun i => source raw i.val).append (shift n w)
  match w with
  | 0 => .ret (.append (.ofFn fun _ => .inl 0) (parts 0))
  | k+1 => .let (.prim BoolGate.not) (.ofFn fun _ => source flag k)
      (.ret (.append (.right _ (.id _)) (.left _ (parts (k+1)))))

/-- Exact result on any message that fits in the buffer, including a
truncated field. On failure the caller must ignore the data wires. -/
theorem field_eq (w : Nat) (m : Message) (fit : m.length ≤ n) :
    (field n w).run @BoolGate.eval id (input n m.length m) =
      Sum.elim (fun _ => decide (m.length < w))
        (Sum.elim (padded w m) (input n (m.drop w).length (m.drop w))) := by
  have bits : Program.feed (Wiring.ofFn (I := buffer n) (O := axis w)
      fun i => source raw i.val) (input n m.length m) = padded w m := by
    funext i
    unfold Program.feed
    erw [Function.comp_apply, Wiring.get_ofFn]
    exact raw_eq _ _ fit _
  cases w with
  | zero =>
    erw [field, Program.run_ret, Program.inputs_pair, Program.inputs_pair, bits, shift_eq _ _ _ fit fit]
    simp only [List.length_drop, Nat.sub_zero]
    congr 1
    funext i
    unfold Program.feed
    erw [Function.comp_apply, Wiring.get_ofFn]
    rfl
  | succ k =>
    erw [field, Program.run_let, Program.run_ret, Program.inputs_pair, Program.inputs_left,
      Program.inputs_right, Program.inputs_id, Program.run_prim, Program.inputs_pair, bits,
      shift_eq _ _ _ fit fit, List.length_drop]
    congr 1
    funext i
    simp only [BoolGate.eval, Program.feed, Function.comp_apply]
    erw [Wiring.get_ofFn, flag_eq _ _ fit]
    by_cases h : k < m.length
    · simp [h, Nat.not_lt.mpr h]
    · simp [h, Nat.lt_succ_of_le (Nat.le_of_not_gt h)]

def unpackField (w : Nat) (out : (fieldOutput n w).Pos → Bool) : Option (Message × Message) :=
  if out (.inl 0) then none else
    let rest := out ∘ Sum.inr ∘ Sum.inr
    some (List.ofFn (out ∘ Sum.inr ∘ Sum.inl),
      (List.finRange n).filterMap fun i => if rest (flag i) then some (rest (raw i)) else none)

private theorem unpad (m : Message) (fit : m.length ≤ n) :
    ((List.finRange n).filterMap fun i =>
      if input n m.length m (flag i) then some (input n m.length m (raw i)) else none) = m := by
  induction n generalizing m with
  | zero =>
    have : m = [] := List.eq_nil_of_length_eq_zero (by omega)
    simp [this]
  | succ n ih =>
    cases m with
    | nil => simp [input, flag]
    | cons b m =>
      rw [List.finRange_succ, List.filterMap_cons, List.filterMap_map]
      simp only [input, flag, raw, Sum.elim_inl, Sum.elim_inr, padded, List.length_cons,
        decide_eq_true_eq, Nat.zero_lt_succ, ↓reduceIte, List.getElem?_cons_zero, Option.getD_some,
        Fin.val_zero, Fin.val_succ, Nat.succ_lt_succ_iff, List.getElem?_cons_succ, Function.comp_def]
      have ht := ih m (by simp at fit; exact fit)
      simp only [input, flag, raw, Sum.elim_inl, Sum.elim_inr, padded, decide_eq_true_eq] at ht
      exact congrArg (List.cons b) ht

def splitField (w : Nat) (m : Message) :=
  unpackField (n := m.length) w ((field m.length w).run @BoolGate.eval id (input m.length m.length m))

theorem unpackField_eq (w : Nat) (m : Message) (fit : m.length ≤ n) :
    unpackField (n := n) w ((field n w).run @BoolGate.eval id (input n m.length m)) =
      if w ≤ m.length then some (m.take w, m.drop w) else none := by
  rw [field_eq _ _ fit]
  by_cases h : w ≤ m.length
  · have e : List.ofFn (padded w m) = m.take w := by
      apply List.ext_getElem
      · simp [Nat.min_eq_left h]
      · intro i hi _
        simp at hi
        simp [padded, Nat.lt_of_lt_of_le hi h]
    simp only [unpackField, Sum.elim_inl, decide_eq_true_eq, Nat.not_lt.mpr h, ↓reduceIte, h]
    erw [e, unpad (n := n) (m.drop w) (by simp; omega)]
  · simp [unpackField, h, Nat.lt_of_not_ge h]

theorem splitField_eq (w : Nat) (m : Message) :
    splitField w m = if w ≤ m.length then some (m.take w, m.drop w) else none :=
  unpackField_eq w m (Nat.le_refl _)

end Constructions.FlockTyped.Frame
