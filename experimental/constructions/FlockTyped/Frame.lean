module

public import verity.protocols.Message
public import verity.circuits.Combinators
public import verity.circuits.Serialization

/-! Field and length readers share a buffer of delivered bits. A scan
marks the leading ones. A one-bit field read checks that the following
zero belongs to the message. The continuation consumes the suffix. -/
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

abbrev buffer (n : Nat) := (Bit).sum ((axis n).sum (axis n))

variable {n : Nat}

/-- The first wire is a verifier-supplied zero for out-of-range reads. -/
def source (side : Fin n → (buffer n).Pos) (i : Nat) : (buffer n).Pos :=
  if h : i < n then side ⟨i,h⟩ else .inl 0

def flag (i : Fin n) : (buffer n).Pos := .inr (.inl i)
def raw (i : Fin n) : (buffer n).Pos := .inr (.inr i)

def shift (n d : Nat) : Wiring (buffer n) (buffer n) :=
  .ofFn (Sum.elim Sum.inl (Sum.elim (fun i => source flag (d + i.val))
    (fun i => source raw (d + i.val))))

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

theorem raw_eq (c : Nat) (m : Message) (fit : m.length ≤ n) (i : Nat) :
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

def contents (n : Nat) (x : (buffer n).Pos → Bool) : Message :=
  (List.finRange n).filterMap fun i => if x (flag i) then some (x (raw i)) else none

def unpackField (w : Nat) (out : (fieldOutput n w).Pos → Bool) : Option (Message × Message) :=
  if out (.inl 0) then none else
    let rest := out ∘ Sum.inr ∘ Sum.inr
    some (List.ofFn (out ∘ Sum.inr ∘ Sum.inl), contents n rest)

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

theorem contents_input (m : Message) (fit : m.length ≤ n) :
    contents n (input n m.length m) = m := unpad m fit

def splitField (w : Nat) (m : Message) :=
  unpackField (n := m.length) w ((field m.length w).run @BoolGate.eval id (input m.length m.length m))

theorem padded_eq (w : Nat) (m : Message) (fit : w ≤ m.length) :
    List.ofFn (padded w m) = m.take w := by
  apply List.ext_getElem
  · simp [Nat.min_eq_left fit]
  intro i hi _
  simp at hi
  simp [padded, Nat.lt_of_lt_of_le hi fit]

theorem unpackField_eq (w : Nat) (m : Message) (fit : m.length ≤ n) :
    unpackField (n := n) w ((field n w).run @BoolGate.eval id (input n m.length m)) =
      if w ≤ m.length then some (m.take w, m.drop w) else none := by
  rw [field_eq _ _ fit]
  by_cases h : w ≤ m.length
  · have e := padded_eq w m h
    simp only [unpackField, contents, Sum.elim_inl, decide_eq_true_eq, Nat.not_lt.mpr h, ↓reduceIte, h]
    erw [e, unpad (n := n) (m.drop w) (by simp; omega)]
  · simp [unpackField, h, Nat.lt_of_not_ge h]

theorem splitField_eq (w : Nat) (m : Message) :
    splitField w m = if w ≤ m.length then some (m.take w, m.drop w) else none :=
  unpackField_eq w m (Nat.le_refl _)

abbrev stream (n : Nat) := batch n Bit Bit

def ones (m : Message) : Nat := (m.takeWhile id).length

theorem ones_le (m : Message) : ones m ≤ m.length := (List.takeWhile_prefix id).length_le

private theorem step_eq (live b : Bool) :
    step.run @BoolGate.eval id (Sum.elim (fun _ => live) fun _ => b) = fun _ => live && b := by
  funext i
  cases i <;> simp only [step, Program.run_let, Program.run_ret, Program.inputs_pair,
    Program.inputs_left, Program.inputs_right, Program.inputs_id] <;>
    simp [Program.binary, Program.run_seq, Program.run_ret, Program.feed, Program.run_prim, BoolGate.eval]

def scanBits (n : Nat) (live : Bool) (m : Message) : (stream n).Pos → Bool :=
  Sum.elim (fun _ => live) fun (i,_) => padded n m i

theorem header_eq (n : Nat) (live : Bool) (m : Message) (i : Fin n) :
    (header n).run @BoolGate.eval id (scanBits n live m) (.inr (i,0)) =
      (live && decide (i.val < ones m)) := by
  induction n generalizing live m with
  | zero => exact Fin.elim0 i
  | succ n ih =>
    let b := m[0]?.getD false
    let first := step.run @BoolGate.eval id (Sum.elim (fun _ => live) fun _ => b)
    have tail : (fun j : Fin n => padded (n+1) m j.succ) = padded n m.tail := by
      funext j
      cases m <;> simp [padded]
    have eq : (fun j : Fin 1 => first (.inl j)) = fun _ => live && b := by
      unfold first
      rw [step_eq]
    cases i using Fin.cases with
    | zero =>
      change first (.inr 0) = _
      unfold first
      rw [step_eq]
      cases m with
      | nil => simp [b, ones]
      | cons a m => cases a <;> simp [b, ones]
    | succ i =>
      change (header n).run @BoolGate.eval id
        (Sum.elim (fun j => first (.inl j)) fun (j,_) => padded (n+1) m j.succ) (.inr (i,0)) = _
      rw [eq]
      have inputEq : (fun p : Fin n × Fin 1 => padded (n+1) m p.1.succ) =
          fun p => padded n m.tail p.1 := by funext p; exact congrFun tail _
      erw [inputEq, ih (live && b) m.tail i]
      cases m with
      | nil => simp [b, ones]
      | cons a m => cases a <;> simp [b, ones] <;> rfl

/-! A prefix of c ones has bit 2^k - 1 set exactly when c ≥ 2^k.
Read that digit and, if set, skip 2^k positions in both the mask and
the message. The remaining count fits in k bits. -/

/-- Search moves the prefix mask and the delivery mask in lockstep.
The second buffer always carries the remaining message. -/
abbrev search (n : Nat) := (buffer n).sum (buffer n)

def advance (n d : Nat) : Wiring (search n) (search n) :=
  ((shift n d).left _).append ((shift n d).right _)

def start (n c : Nat) (m : Message) : (search n).Pos → Bool :=
  Sum.elim (input n c m) (input n m.length m)

theorem advance_eq (c d : Nat) (m : Message) (fit : c ≤ n) (size : m.length ≤ n) :
    Program.feed (advance n d) (start n c m) = start n (c-d) (m.drop d) := by
  unfold advance start
  rw [Program.inputs_pair, Program.inputs_left, Program.inputs_right]
  simp only [Sum.elim_inl, Sum.elim_inr, shift_eq c d m fit size, shift_eq _ d m size size,
    List.length_drop]

def probe (n k : Nat) : (search n).Pos := .inl (source flag (2 ^ k - 1))

def result (O : Shape) : Nat → Shape
  | 0 => O
  | k+1 => (Bit).sum (result O k)

variable {O : Shape}

def locate (p : Program BoolGate (buffer n) O) : (k : Nat) → Program BoolGate (search n) (result O k)
  | 0 => .ret (.right _ (.id _)) ≫ p
  | k+1 =>
    let move := Program.branch (probe n k) (.ret (advance n (2 ^ k))) (.ret (.id _))
    .let (move ≫ locate p k) (.id _) (.ret (.append
      (.ofFn fun _ => .inl (probe n k)) (.right _ (.id _))))

def unpack (O : Shape) : (k : Nat) → ((result O k).Pos → Bool) →
    Nat × (O.Pos → Bool)
  | 0, out => (0,out)
  | k+1, out =>
    let (count, data) := unpack O k (out ∘ Sum.inr)
    ((if out (.inl 0) then 2 ^ k else 0) + count, data)

theorem locate_eq (p : Program BoolGate (buffer n) O) (k c : Nat) (m : Message) (fit : c ≤ n) (size : m.length ≤ n)
    (bound : c < 2 ^ k) :
    unpack O k ((locate p k).run @BoolGate.eval id (start n c m)) =
      (c, p.run @BoolGate.eval id (input n (m.drop c).length (m.drop c))) := by
  induction k generalizing c m with
  | zero =>
    have : c = 0 := by simp at bound; exact bound
    subst c
    erw [locate, Program.run_seq, Program.run_ret, Program.inputs_right, Program.inputs_id]
    rfl
  | succ k ih =>
    rw [Nat.pow_succ] at bound
    have test : start n c m (probe n k) = decide (2 ^ k ≤ c) := by
      unfold probe start
      rw [Sum.elim_inl]
      rw [flag_eq _ _ fit]
      have := Nat.two_pow_pos k
      simp [show 2 ^ k - 1 < c ↔ 2 ^ k ≤ c by omega]
    rw [locate, Program.run_let, Program.inputs_id]
    erw [Program.run_ret, Program.inputs_pair,
      Program.inputs_right, Program.inputs_id]
    rw [Program.run_seq, Program.run_branch]
    simp only [unpack, Program.feed, Function.comp_def, Wiring.get_ofFn,
      Sum.elim_inl, Sum.elim_inr, test, id_eq]
    by_cases h : 2 ^ k ≤ c
    · simp only [h, decide_true, ↓reduceIte, Program.run_ret, advance_eq c _ m fit size]
      erw [ih (c - 2 ^ k) (m.drop (2 ^ k)) (by omega) (by simp; omega) (by omega)]
      simp only [List.drop_drop]
      rw [Nat.add_sub_of_le h]
    · simp only [h, decide_false, Bool.false_eq_true, ↓reduceIte, Program.run_ret, Program.inputs_id,
        Nat.zero_add]
      exact ih c m fit size (by omega)

def prepare (n : Nat) : Program BoolGate (buffer n) (stream n) :=
  .let (.prim (.const true)) (.ofFn Fin.elim0)
    (.ret (.ofFn (Sum.elim Sum.inr fun p => .inl (raw p.1))))

def join (n : Nat) : Wiring ((buffer n).sum (stream n)) (search n) :=
  .append (.ofFn (Sum.elim (fun i => .inl (.inl i)) (Sum.elim
    (fun i => .inr (.inr (i,0))) (fun i => .inl (raw i))))) (.left _ (.id _))

/-- Stop before the delimiter. Use `withLength` to require and consume it. -/
def afterOnes (p : Program BoolGate (buffer n) O) : Program BoolGate (buffer n) (result O (n.log2+1)) :=
  .let (prepare n ≫ header n) (.id _) (.ret (join n) ≫ locate p (n.log2+1))

theorem prepare_eq (m : Message) :
    (prepare n).run @BoolGate.eval id (input n m.length m) = scanBits n true m := by
  erw [prepare, Program.run_let, Program.run_ret, Program.run_prim]
  funext i
  unfold Program.feed
  erw [Function.comp_apply, Wiring.get_ofFn]
  cases i <;> rfl

theorem join_eq (m : Message) :
    Program.feed (join n) (Sum.elim (input n m.length m)
      ((header n).run @BoolGate.eval id (scanBits n true m))) = start n (ones m) m := by
  erw [join, Program.inputs_pair, Program.inputs_left, Program.inputs_id]
  unfold start
  refine congrArg (fun f => Sum.elim f (input n m.length m)) ?_
  funext i
  unfold Program.feed
  erw [Function.comp_apply, Wiring.get_ofFn]
  match i with
  | .inl _ => rfl
  | .inr (.inr _) => rfl
  | .inr (.inl i) => exact header_eq n true m i |>.trans (Bool.true_and _)

theorem afterOnes_eq (p : Program BoolGate (buffer n) O) (m : Message) (size : m.length ≤ n) :
    unpack O (n.log2 + 1) ((afterOnes p).run @BoolGate.eval id (input n m.length m)) =
      (ones m, p.run @BoolGate.eval id
        (input n (m.drop (ones m)).length (m.drop (ones m)))) := by
  rw [afterOnes, Program.run_let, Program.inputs_id, Program.run_seq (prepare n) (header n), prepare_eq,
    Program.run_seq, Program.run_ret, join_eq]
  have fit := Nat.le_trans (ones_le m) size
  exact locate_eq p _ _ m fit size (Nat.lt_of_le_of_lt fit Nat.lt_log2_self)

/-- Consume the delimiter as a delivered bit. Its position follows the
maximal run of ones, so the only possible delivered value is zero. -/
def delimiter (p : Program BoolGate (buffer n) O) :
    Program BoolGate (buffer n) ((Bit).sum O) :=
  .let (field n 1) (.id _) <|
    .let p (.right _ (.right _ (.right _ (.id _)))) <|
      .ret (.append (.ofFn fun i => .inl (.inr (.inl i))) (.right _ (.id _)))

theorem delimiter_eq (p : Program BoolGate (buffer n) O) (m : Message) (fit : m.length ≤ n) :
    (delimiter p).run @BoolGate.eval id (input n m.length m) =
      Sum.elim (fun _ => decide (m.length < 1))
        (p.run @BoolGate.eval id (input n (m.drop 1).length (m.drop 1))) := by
  rw [delimiter, Program.run_let, Program.inputs_id, field_eq _ _ fit, Program.run_let]
  erw [Program.run_ret, Program.inputs_pair]
  simp only [Program.inputs_right, Program.inputs_id, Sum.elim_inr]
  funext i
  cases i with
  | inl i =>
    unfold Program.feed
    erw [Sum.elim_inl, Function.comp_apply, Wiring.get_ofFn]
    rfl
  | inr i => rfl

/-- A unary length followed by any reader on the same buffer. -/
def withLength (p : Program BoolGate (buffer n) O) := afterOnes (delimiter p)

def decode (n : Nat) (O : Shape) (out : (result ((Bit).sum O) (n.log2+1)).Pos → Bool) :
    Option (Nat × (O.Pos → Bool)) :=
  let (c, y) := unpack ((Bit).sum O) (n.log2+1) out
  if y (.inl 0) then none else some (c, y ∘ Sum.inr)

theorem withLength_eq (p : Program BoolGate (buffer n) O) (m : Message) (fit : m.length ≤ n) :
    decode n O ((withLength p).run @BoolGate.eval id (input n m.length m)) =
      if ones m < m.length then
        let rest := m.drop (ones m + 1)
        some (ones m, p.run @BoolGate.eval id (input n rest.length rest))
      else none := by
  unfold withLength decode
  rw [afterOnes_eq _ _ fit, delimiter_eq _ _ (by simp; omega)]
  simp only [List.length_drop, List.drop_drop, Sum.elim_inl, decide_eq_true_eq]
  split <;> split <;> first | rfl | omega

def read (m : Message) : Option (Nat × Message) :=
  let p := withLength (n := m.length) (.ret (.id _))
  (decode m.length (buffer m.length) (p.run @BoolGate.eval id (input m.length m.length m))).map
    fun (c, rest) => (c, contents m.length rest)

theorem read_eq (m : Message) :
    read m = if ones m < m.length then some (ones m, m.drop (ones m + 1)) else none := by
  unfold read
  dsimp only
  rw [withLength_eq _ _ (Nat.le_refl _)]
  split
  · simp only [Option.map_some, Program.run_ret, Program.inputs_id, contents]
    rw [unpad _ (by simp)]
  · rfl

theorem read_nil : read [] = none := by simp [read_eq]

theorem read_stop (m : Message) : read (false :: m) = some (0, m) := by
  simp [read_eq, ones]

theorem read_more (m : Message) :
    read (true :: m) = (read m).map fun (n, rest) => (n + 1, rest) := by
  by_cases h : (m.takeWhile id).length < m.length <;> simp [read_eq, ones, h]

/-- The continuation sees exactly the suffix of the ordinary list reader.
If the delimiter was absent the result is discarded. -/
theorem withLength_read (p : Program BoolGate (buffer n) O) (m : Message) (fit : m.length ≤ n) :
    decode n O ((withLength p).run @BoolGate.eval id (input n m.length m)) =
      (read m).map fun (c, rest) => (c, p.run @BoolGate.eval id (input n rest.length rest)) := by
  rw [withLength_eq p m fit, read_eq]
  split <;> rfl

/-- Each set digit of the count advances the buffer by that many fields.
The low digits run first, so each branch only rewires the buffer. -/
def skipFields (n w : Nat) : (k : Nat) → Program BoolGate (result (buffer n) k) (buffer n)
  | 0 => .ret (.id _)
  | k+1 =>
    .let (skipFields n w k) (.right _ (.id _))
      (.branch (.inl (.inl 0)) (.ret (.right _ (shift n (2^k * w)))) (.ret (.right _ (.id _))))

theorem skipFields_eq (w k : Nat) (out : (result (buffer n) k).Pos → Bool)
    (m : Message) (fit : m.length ≤ n)
    (h : (unpack (buffer n) k out).2 = input n m.length m) :
    (skipFields n w k).run @BoolGate.eval id out =
      let rest := m.drop ((unpack (buffer n) k out).1 * w)
      input n rest.length rest := by
  induction k with
  | zero =>
    erw [skipFields, Program.run_ret, Program.inputs_id]
    simpa [unpack] using h
  | succ k ih =>
    simp only [unpack] at h ⊢
    erw [skipFields, Program.run_let, Program.inputs_right, Program.inputs_id,
      Program.run_branch, Program.run_ret, Program.run_ret]
    simp only [Program.inputs_right, Program.inputs_id, Sum.elim_inr, id_eq]
    erw [ih _ h, Sum.elim_inl]
    split
    · rw [shift_eq _ _ _ (by simp; omega) (by simp; omega)]
      simp only [List.length_drop, List.drop_drop, Nat.sub_sub, Nat.add_mul]
      rw [Nat.add_comm (2^k * w)]
    · simp

/-- Keep the delimiter in front of the data while advancing by the payload
size. One final delivery check covers both empty and nonempty lists. -/
def withFields (w : Nat) (p : Program BoolGate (buffer n) O) :=
  afterOnes (n := n) (.ret (.id _)) ≫
    .let (skipFields n w (n.log2+1) ≫ delimiter p) (.id _) (.ret (.id _))

abbrev fieldsOutput (n : Nat) (O : Shape) :=
  (result (buffer n) (n.log2+1)).sum ((Bit).sum O)

def decodeFields (n w : Nat) (O : Shape) (out : (fieldsOutput n O).Pos → Bool) :
    Option (Nat × Message × (O.Pos → Bool)) :=
  let (c, data) := unpack (buffer n) (n.log2+1) (out ∘ Sum.inl)
  if out (.inr (.inl 0)) then none
  else some (c, ((contents n data).drop 1).take (c*w), out ∘ Sum.inr ∘ Sum.inr)

theorem withFields_read (w : Nat) (p : Program BoolGate (buffer n) O)
    (m : Message) (fit : m.length ≤ n) :
    decodeFields n w O ((withFields w p).run @BoolGate.eval id (input n m.length m)) =
      (read m).bind fun (c, body) =>
        if c*w ≤ body.length then
          let rest := body.drop (c*w)
          some (c, body.take (c*w), p.run @BoolGate.eval id (input n rest.length rest))
        else none := by
  have h := afterOnes_eq (O := buffer n) (.ret (.id _)) m fit
  rw [Program.run_ret, Program.inputs_id] at h
  have size : (m.drop (ones m)).length ≤ n := by simp; omega
  have skip := skipFields_eq w _ _ _ size (congrArg Prod.snd h)
  simp only [h] at skip
  unfold withFields
  rw [Program.run_seq, Program.run_let, Program.inputs_id, Program.run_ret, Program.inputs_id,
    Program.run_seq, skip, delimiter_eq _ _ (by simp; omega)]
  unfold decodeFields
  simp only [Function.comp_def, Sum.elim_inl, Sum.elim_inr, decide_eq_true_eq]
  erw [h, read_eq]
  simp only [contents]
  rw [unpad _ size]
  simp only [List.length_drop, List.drop_drop]
  by_cases valid : ones m < m.length
  · rw [ite_eq_left valid]
    simp only [Option.bind_some, List.length_drop, List.drop_drop, Nat.sub_sub]
    rw [show ones m + ones m * w + 1 = ones m + 1 + ones m * w by omega]
    split <;> split <;> first | rfl | omega
  · rw [ite_eq_right valid, ite_eq_left (by omega)]
    rfl

end Constructions.FlockTyped.Frame
