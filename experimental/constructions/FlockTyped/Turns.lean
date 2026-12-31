module

public import constructions.FlockTyped.Values
public import constructions.FlockTyped.Nested
public import constructions.Common.Chain

/-! A conversation of the prover and the verifier as a chain of Common's (`Common.chain`): its moves, each the
prover's message or the verifier's coins, each turn delivered every message before it; then the verifier's test on
the draws and the prover's messages. Each message and each draw is a value written by a `Format`. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds

/-- How a value is written on a wire. -/
structure Codec (X : Type) where
  encode : X → Message
  decode : Message → Option X

/-! ## Formats: how a value is written on a wire, and read back from the front of one -/

/-- A value written as bits, and read from the front of a message, with what is left. -/
structure Format (X : Type) where
  write : X → Message
  read : Message → Option (X × Message)

def Codec.bit : Codec Bool := ⟨fun b => [b], List.head?⟩

namespace Format
variable {X Y : Type}

/-- A message holding exactly one value. -/
def codec (f : Format X) : Codec X where
  encode := f.write
  decode m := match f.read m with
    | some (x, []) => some x
    | _ => none

/-- A value of a fixed width, by its codec. -/
def fixed (c : Codec X) (width : Nat) : Format X where
  write := c.encode
  read m := (Frame.splitField width m).bind fun (bits, rest) => (c.decode bits).map (·, rest)

theorem fixed_read (c : Codec X) (width : Nat) (m : Message) :
    (fixed c width).read m =
      if width ≤ m.length then (c.decode (m.take width)).map (·, m.drop width) else none := by
  simp only [fixed, Frame.splitField_eq]
  split <;> rfl

/-- Inspect only the prefix being decoded. Recounting the remainder for
every field makes a message with many fixed fields quadratic to read. -/
def readFixed (c : Codec X) (width : Nat) : Format X where
  write := c.encode
  read m :=
    let (bits, rest) := m.splitAt width
    if bits.length = width then (c.decode bits).map (·, rest) else none

@[csimp] theorem fixed_eq : @fixed = @readFixed := by
  funext X c width
  unfold fixed readFixed
  congr 1
  funext m
  simp only [Frame.splitField_eq, List.splitAt_eq, List.length_take]
  split <;> split <;> first | rfl | omega

def pair (f : Format X) (g : Format Y) : Format (X × Y) where
  write p := f.write p.1 ++ g.write p.2
  read m := (f.read m).bind fun (x, m) => (g.read m).map fun (y, m) => ((x, y), m)

def map (f : Format X) (to : X → Y) (back : Y → X) : Format Y where
  write := f.write ∘ back
  read m := (f.read m).map fun (x, m) => (to x, m)

def writeVector (f : Format X) : (n : Nat) → (Fin n → X) → Message
  | 0, _ => []
  | n + 1, v => f.write (v 0) ++ writeVector f n (fun i => v i.succ)

def readVector (f : Format X) : (n : Nat) → Message → Option ((Fin n → X) × Message)
  | 0, m => some (Fin.elim0, m)
  | n + 1, m => (f.read m).bind fun (x, m) => (readVector f n m).map fun (v, m) => (prepend x v, m)

/-- n values, one after another. -/
def vector (f : Format X) (n : Nat) : Format (Fin n → X) := ⟨writeVector f n, readVector f n⟩

def readCount (f : Format X) : Nat → Message → Option (List X × Message)
  | 0, m => some ([], m)
  | n + 1, m => (f.read m).bind fun (x, m) => (readCount f n m).map fun (xs, m) => (x :: xs, m)

/-- Accumulate in reverse order so the peer's count never sets the stack depth. -/
def readCountAcc (f : Format X) : Nat → Message → List X → Option (List X × Message)
  | 0, m, xs => some (xs.reverse, m)
  | n + 1, m, xs =>
    match f.read m with
    | none => none
    | some (x, rest) => readCountAcc f n rest (x :: xs)

theorem readCountAcc_eq (f : Format X) (n : Nat) (m : Message) (xs : List X) :
    readCountAcc f n m xs = (readCount f n m).map fun (ys, rest) => (xs.reverse ++ ys, rest) := by
  induction n generalizing m xs with
  | zero => simp [readCountAcc, readCount]
  | succ n ih =>
    cases h : f.read m with
    | none => simp [readCountAcc, readCount, h]
    | some p =>
      obtain ⟨x, rest⟩ := p
      simp [readCountAcc, readCount, h, ih, Option.map_map, Function.comp_def]

def readCountTR (f : Format X) (n : Nat) (m : Message) := readCountAcc f n m []

@[csimp] theorem readCount_eq : @readCount = @readCountTR := by
  funext X f n m
  simp [readCountTR, readCountAcc_eq]

/-- A list of a length both sides know. -/
def count (f : Format X) (n : Nat) : Format (List X) := ⟨fun xs => (xs.map f.write).flatten, readCount f n⟩

/-- A length in unary: that many ones, then a zero. -/
def readLength : Message → Option (Nat × Message)
  | [] => none
  | false :: m => some (0, m)
  | true :: m => (readLength m).map fun (n, m) => (n + 1, m)

/-- A missing terminator is a parse failure even after a long run of ones. -/
def readLengthAcc : Message → Nat → Option (Nat × Message)
  | [], _ => none
  | false :: m, n => some (n, m)
  | true :: m, n => readLengthAcc m (n + 1)

theorem readLengthAcc_eq (m : Message) (n : Nat) :
    readLengthAcc m n = (readLength m).map fun (k, rest) => (n + k, rest) := by
  induction m generalizing n with
  | nil => rfl
  | cons b m ih =>
    cases b
    · simp [readLengthAcc, readLength]
    · rw [readLengthAcc, ih, readLength]
      cases readLength m <;> simp [Nat.add_assoc, Nat.add_comm 1]

def readLengthTR (m : Message) := readLengthAcc m 0

theorem frame_read (m : Message) : Frame.read m = readLength m := by
  induction m with
  | nil => exact Frame.read_nil
  | cons b m ih =>
    cases b
    · exact Frame.read_stop m
    · rw [Frame.read_more, ih, readLength]

/-- The native reader stops as soon as it finds the delimiter. -/
@[csimp] theorem readLength_eq : Frame.read = readLengthTR := by
  funext m
  simp [frame_read, readLengthTR, readLengthAcc_eq]

/-- A list of any length: its length, then its values. -/
def list (f : Format X) : Format (List X) where
  write xs := List.replicate xs.length true ++ false :: (xs.map f.write).flatten
  read m := (Frame.read m).bind fun (n, m) => readCount f n m

def bit : Format Bool := fixed Codec.bit 1

private theorem count_bits (c : Nat) (m : Message) :
    readCount bit c m = if c ≤ m.length then some (m.take c, m.drop c) else none := by
  induction c generalizing m with
  | zero => simp [readCount]
  | succ c ih =>
    cases m with
    | nil => simp [readCount, bit, fixed_read]
    | cons b m =>
      rw [readCount, bit, fixed_read]
      simp only [List.length_cons, Nat.succ_le_succ_iff, Nat.zero_le, ↓reduceIte,
        List.take_succ_cons, List.take_zero, List.drop_succ_cons, List.drop_zero,
        Codec.bit, List.head?_cons, Option.map_some, Option.bind_some]
      erw [ih]
      split <;> rfl

/-- Replacing a length-prefixed bit list (for example a Merkle salt)
preserves its value, rejection and the input of any following circuit. -/
theorem list_bit_read {n : Nat} {O : Circuit.Shape}
    (p : Circuit.Program Circuit.BoolGate (Frame.buffer n) O)
    (m : Message) (fit : m.length ≤ n) :
    (Frame.decodeFields n 1 O ((Frame.withFields 1 p).run @Circuit.BoolGate.eval id
      (Frame.input n m.length m))).map (fun (_, bits, y) => (bits, y)) =
      ((list bit).read m).map fun (bits, rest) =>
        (bits, p.run @Circuit.BoolGate.eval id (Frame.input n rest.length rest)) := by
  rw [Frame.withFields_read _ _ _ fit]
  simp only [list, Nat.mul_one, count_bits]
  cases Frame.read m with
  | none => rfl
  | some pair =>
    simp only [Option.bind_some]
    split <;> rfl

def word : Format Word := vector bit 128

/-- A successful read consumes exactly w bits. Its decoder may reject
any pattern, but only sees those w bits. -/
def Width (r : Message → Option (X × Message)) (w : Nat) : Prop :=
  ∃ decode : Message → Option X, ∀ m, r m =
    if w ≤ m.length then (decode (m.take w)).map (·, m.drop w) else none

theorem width_fixed (c : Codec X) (w : Nat) : Width (fixed c w).read w :=
  ⟨c.decode, fixed_read c w⟩

theorem Width.pure (x : X) : Width (fun m => some (x, m)) 0 :=
  ⟨fun _ => some x, by simp⟩

theorem Width.join {Z : Type} {r : Message → Option (X × Message)}
    {s : Message → Option (Y × Message)} {a b : Nat} (h : Width r a) (k : Width s b)
    (f : X → Y → Z) :
    Width (fun m => (r m).bind fun (x, t) => (s t).map fun (y, u) => (f x y, u)) (a+b) := by
  obtain ⟨d, hd⟩ := h
  obtain ⟨e, he⟩ := k
  refine ⟨fun m => (d (m.take a)).bind fun x => (e (m.drop a)).map (f x), fun m => ?_⟩
  simp only [hd]
  by_cases ha : a ≤ m.length
  · rw [ite_eq_left ha]
    simp only [List.take_take, Nat.min_eq_left (Nat.le_add_right a b), List.drop_take,
      Nat.add_sub_cancel_left]
    cases d (m.take a) with
    | none => simp
    | some x =>
      simp only [Option.map_some, Option.bind_some, he, List.length_drop, List.drop_drop]
      by_cases hb : a+b ≤ m.length
      · rw [ite_eq_left hb, ite_eq_left (by omega)]
        cases e ((m.drop a).take b) <;> rfl
      · rw [ite_eq_right hb, ite_eq_right (by omega)]
        rfl
  · rw [ite_eq_right ha, ite_eq_right (by omega)]
    rfl

theorem Width.count {f : Format X} {w : Nat} (h : Width f.read w) (n : Nat) :
    Width (readCount f n) (n*w) := by
  induction n with
  | zero => rw [Nat.zero_mul]; exact Width.pure []
  | succ n ih =>
    rw [Nat.succ_mul, Nat.add_comm (n*w) w]
    exact h.join ih List.cons

theorem Width.vector {f : Format X} {w : Nat} (h : Width f.read w) (n : Nat) :
    Width (readVector f n) (n*w) := by
  induction n with
  | zero => rw [Nat.zero_mul]; exact Width.pure Fin.elim0
  | succ n ih =>
    rw [Nat.succ_mul, Nat.add_comm (n*w) w]
    exact h.join ih prepend

/-- Check the complete span in the circuit before interpreting any element. -/
def fields (f : Format X) (w : Nat) (_ : Width f.read w) : Format (List X) where
  write := (list f).write
  read m :=
    let n := m.length
    let p := Frame.withFields w (n := n) (.ret (.id _))
    (Frame.decodeFields n w (Frame.buffer n) (p.run @Circuit.BoolGate.eval id
      (Frame.input n n m))).bind fun (c, data, rest) =>
        (readCount f c data).map fun (xs, _) => (xs, Frame.contents n rest)

theorem fields_eq (f : Format X) (w : Nat) (h : Width f.read w) : fields f w h = list f := by
  unfold fields list
  congr 1
  funext m
  simp only [Frame.withFields_read _ _ _ (Nat.le_refl m.length)]
  cases hr : Frame.read m with
  | none => rfl
  | some pair =>
    obtain ⟨c, body⟩ := pair
    have fit : body.length ≤ m.length := by
      rw [Frame.read_eq] at hr
      split at hr <;> simp at hr
      rw [← hr.2, List.length_drop]
      omega
    obtain ⟨d, hd⟩ := h.count c
    simp only [Option.bind_some, hd]
    split
    · rename_i hw
      simp only [Option.bind_some, Circuit.Program.run_ret, Circuit.Program.inputs_id,
        hd, List.length_take, Nat.min_eq_left hw, Nat.le_refl, ↓reduceIte, List.take_take, Nat.min_self]
      rw [Frame.contents_input _ (by simp; omega)]
      cases d (body.take (c*w)) <;> rfl
    · rfl

/-- The native reader can decode directly from the message, avoiding a
copy of the payload and preserving the tail-recursive list traversal. -/
def readFields (f : Format X) (w : Nat) (_ : Width f.read w) := list f

@[csimp] theorem native_fields : @fields = @readFields := by
  funext X f w h
  exact fields_eq f w h

def words := fields word 128 ((width_fixed Codec.bit 1).vector 128)

def fixedList (c : Codec X) (w : Nat) := fields (fixed c w) w (width_fixed c w)

theorem words_eq : words = list word := fields_eq _ _ _

/-- Salt bits use the same framing as rows and authentication paths. -/
def bits : Format Message := fixedList Codec.bit 1

theorem bits_eq : bits = list bit := fields_eq _ _ (width_fixed Codec.bit 1)

/-- Native execution splits once, avoiding one field read per salt bit. -/
def splitBits : Format Message where
  write := (list bit).write
  read m := (Frame.read m).bind fun (c, body) =>
    let (data, rest) := body.splitAt c
    if data.length = c then some (data, rest) else none

@[csimp] theorem splitBits_eq : bits = splitBits := by
  rw [bits_eq]
  unfold splitBits list
  congr 1
  funext m
  simp only [count_bits, List.splitAt_eq, List.length_take]
  cases Frame.read m with
  | none => rfl
  | some pair =>
    simp only [Option.bind_some]
    split <;> split <;> first | rfl | omega

/-- The circuit checks structural boundaries. An element codec can still
reject a payload that fits. Whenever decoding succeeds the tails agree. -/
def Tracks (f : Format X) (r : Message → Option Message) : Prop :=
  ∀ m x t, f.read m = some (x,t) → r m = some t

theorem Width.tracks {f : Format X} {w : Nat} (h : Width f.read w) :
    Tracks (list f) (Frame.skipBlock w) := by
  intro m xs t ok
  simp only [list] at ok
  unfold Frame.skipBlock
  cases hr : Frame.read m with
  | none => simp [hr] at ok
  | some pair =>
    obtain ⟨c, body⟩ := pair
    obtain ⟨d, hd⟩ := h.count c
    simp only [hr, Option.bind_some, hd] at ok
    simp only [Option.bind_some]
    split at ok
    · rename_i hw
      rw [ite_eq_left hw]
      obtain ⟨_, _, eq⟩ := Option.map_eq_some_iff.mp ok
      exact congrArg some (congrArg Prod.snd eq)
    · contradiction

theorem Tracks.count {f : Format X} {r : Message → Option Message} (h : Tracks f r)
    (c : Nat) (m : Message) (xs : List X) (t : Message) (ok : readCount f c m = some (xs,t)) :
    Frame.times r c (some m) = some t := by
  induction c generalizing m xs with
  | zero => simp [readCount] at ok; rw [Frame.times, ok.2]
  | succ c ih =>
    rw [readCount] at ok
    cases hr : f.read m with
    | none => simp [hr] at ok
    | some pair =>
      obtain ⟨x, body⟩ := pair
      rw [Frame.times, Option.bind_some, h _ _ _ hr]
      simp only [hr, Option.bind_some] at ok
      cases hb : readCount f c body with
      | none => simp [hb] at ok
      | some pair =>
        obtain ⟨ys, u⟩ := pair
        simp [hb] at ok
        rw [ok.2] at hb
        exact ih body ys hb

theorem Tracks.list {f : Format X} {r : Message → Option Message} (h : Tracks f r) :
    Tracks (Format.list f) (Frame.skipList r) := by
  intro m xs t ok
  simp only [Format.list, Frame.read_eq] at ok
  unfold Frame.skipList
  rw [Frame.read_eq]
  split at ok
  · rename_i fit
    rw [ite_eq_left fit]
    exact h.count _ _ xs _ ok
  · contradiction

theorem Tracks.pair {f : Format X} {g : Format Y} {r s : Message → Option Message}
    (h : Tracks f r) (k : Tracks g s) :
    Tracks (f.pair g) (fun m => (r m).bind s) := by
  intro m xy t ok
  simp only [Format.pair] at ok
  obtain ⟨⟨x,u⟩, hx, hy⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨⟨y,v⟩, hv, e⟩ := Option.map_eq_some_iff.mp hy
  cases e
  dsimp only at hv ⊢
  rw [h _ _ _ hx, Option.bind_some, k _ _ _ hv]

theorem Tracks.map {f : Format X} {r : Message → Option Message}
    (h : Tracks f r) (to : X → Y) (back : Y → X) : Tracks (f.map to back) r := by
  intro m y t ok
  obtain ⟨⟨x,u⟩, hx, e⟩ := Option.map_eq_some_iff.mp ok
  cases e
  exact h _ _ _ hx

/-- The circuit supplies the unread suffix. The typed reader interprets the
values and can still reject a complete but invalid payload. -/
def framed (f : Format X) {r : Message → Option Message}
    (p : ∀ n, Circuit.Program Circuit.BoolGate (Frame.buffer n) (Frame.cursor n))
    (_ : ∀ n, Frame.Advances (p n) r) (_ : Tracks f r) : Format X where
  write := f.write
  read m := do
    let n := m.length
    let rest ← Frame.remaining ((p n).run @Circuit.BoolGate.eval id (Frame.delivered n m))
    let (x, _) ← f.read m
    pure (x, Frame.contents n rest)

theorem framed_eq (f : Format X) {r : Message → Option Message}
    (p : ∀ n, Circuit.Program Circuit.BoolGate (Frame.buffer n) (Frame.cursor n))
    (hp : ∀ n, Frame.Advances (p n) r) (h : Tracks f r) :
    framed f p hp h = f := by
  cases f with
  | mk write read =>
    unfold framed
    congr 1
    funext m
    have eq := (hp m.length).read m (Nat.le_refl _)
    dsimp only
    cases ok : read m with
    | none =>
      cases Frame.remaining _ <;> rfl
    | some pair =>
      obtain ⟨x,t⟩ := pair
      rw [h m x t ok] at eq
      cases hr : Frame.remaining _ with
      | none => simp [hr] at eq
      | some rest =>
        simp [hr] at eq
        rw [← eq]
        rfl

theorem tracks_framed (f : Format X) {r : Message → Option Message}
    (p : ∀ n, Circuit.Program Circuit.BoolGate (Frame.buffer n) (Frame.cursor n))
    (hp : ∀ n, Frame.Advances (p n) r) (h : Tracks f r) :
    Tracks (framed f p hp h) r := by
  rw [framed_eq]
  exact h

theorem Width.tracks_fixed {f : Format X} {w : Nat} (h : Width f.read w) :
    Tracks f (Frame.skipFixed w) := by
  obtain ⟨d, hd⟩ := h
  intro m x t ok
  rw [hd] at ok
  unfold Frame.skipFixed
  split at ok
  · rename_i fit
    rw [ite_eq_left fit]
    obtain ⟨_, _, eq⟩ := Option.map_eq_some_iff.mp ok
    exact congrArg some (congrArg Prod.snd eq)
  · contradiction

theorem Width.pair {f : Format X} {g : Format Y} {w v : Nat}
    (h : Width f.read w) (k : Width g.read v) :
    Width (f.pair g).read (w + v) := h.join k Prod.mk

def readFramed (f : Format X) {r : Message → Option Message}
    (p : ∀ n, Circuit.Program Circuit.BoolGate (Frame.buffer n) (Frame.cursor n))
    (_ : ∀ n, Frame.Advances (p n) r) (_ : Tracks f r) := f

@[csimp] theorem native_framed : @framed = @readFramed := by
  funext X f r p hp h
  exact framed_eq f p hp h

def blocks (f : Format X) (w : Nat) (h : Tracks f (Frame.skipBlock w)) :=
  framed (list f) (fun n => Frame.loop (Frame.block n w))
    (fun n => (Frame.advances_block n w).loop) h.list

theorem blocks_eq (f : Format X) (w : Nat) (h : Tracks f (Frame.skipBlock w)) :
    blocks f w h = list f := by rw [blocks, framed_eq]

theorem tracks_blocks (f : Format X) (w : Nat) (h : Tracks f (Frame.skipBlock w)) :
    Tracks (blocks f w h) (Frame.skipList (Frame.skipBlock w)) := by
  rw [blocks_eq]
  exact h.list

def rows := blocks words 128 (by
  rw [words_eq]
  exact Width.tracks (f := word) ((width_fixed Codec.bit 1).vector 128))

def salts := blocks bits 1 (by
  rw [bits_eq]
  exact Width.tracks (f := bit) (width_fixed Codec.bit 1))

def paths (c : Codec X) (w : Nat) := blocks (fixedList c w) w (by
  rw [fixedList, fields_eq]
  exact Width.tracks (f := fixed c w) (width_fixed c w))

theorem rows_eq : rows = list words := by rw [rows, blocks_eq]
theorem salts_eq : salts = list bits := by rw [salts, blocks_eq]
theorem paths_eq (c : Codec X) (w : Nat) : paths c w = list (fixedList c w) := by
  rw [paths, blocks_eq]

end Format

/-! ## The moves, and the conversation as a chain of Common's -/

/-- The two parties. -/
abbrev prover : Party := "prover"
abbrev verifier : Party := "verifier"

theorem verifier_ne_prover : verifier ≠ prover := by decide

/-- The private inputs: the prover's message at its k-th turn, the verifier's k-th draw. -/
inductive Ask : Inputs where
  | reply (k : Nat) : Ask prover Message
  | coins (k : Nat) : Ask verifier Message

/-- A move: the prover's message, or the verifier's coins of this many bits. -/
inductive Move where
  | send
  | draw (bits : Nat)

/-- n rounds of a sumcheck: each the prover's message, then the verifier's coins. -/
def rounds (n bits : Nat) : List Move := (List.replicate n [Move.send, .draw bits]).flatten

/-- The moves' actions on a chain, the prover's turns counted from r and the draws from k. Each turn is delivered
every earlier message. -/
def actions : Nat → Nat → List Move → List (∀ n, Local Ask n)
  | _, _, [] => []
  | r, k, .send :: ts => (fun _ => .atParty prover (.ask (.reply r)) fun m _ => some m) :: actions (r + 1) k ts
  | r, k, .draw bits :: ts => (fun _ => .issue verifier (.coins k, bits)) :: actions r (k + 1) ts

/-- The messages of the moves split into the prover's and the draws, in order. -/
def split : List Move → List Message → List Message × List Message
  | .send :: ts, m :: ms => let (rs, ds) := split ts ms; (m :: rs, ds)
  | .draw _ :: ts, m :: ms => let (rs, ds) := split ts ms; (rs, m :: ds)
  | _, _ => ([], [])

/-- **A conversation**: the moves, then the verifier's test, `decide` on all the draws, one after another, and the
prover's messages. -/
def converse (ts : List Move) (decide : Message → List Message → Bool) : Protocol (Local Ask) (Fin 1) Unit :=
  Common.chain 0 (actions 0 0 ts ++ [fun _ => .test verifier fun xs => decide (split ts xs.tail).2.flatten (split ts xs.tail).1])

/-- The verifier's inputs: its k-th draw is `drawn`'s k-th. -/
def coinInput (drawn : List Message) : Nat → Provider Ask Id := fun _ {_ _} r => match r with
  | .reply _ => none
  | .coins k => drawn[k]?

/-- The messages of the moves' run against any prover σ, the verifier drawing `drawn`, one a move. -/
def chainMessages (ts : List Move) (σ : Execution.Strategy) (drawn : List Message) : List (Option Message) :=
  Common.said ((actions 0 0 ts).foldl (Common.turn σ prover (coinInput drawn) []) [])

/-- The verdict of that run. -/
def verdictRun (ts : List Move) (decide : Message → List Message → Bool) (σ : Execution.Strategy)
    (drawn : List Message) : Option Message :=
  Common.outcome σ prover (coinInput drawn) [] (converse ts decide)

/-- The draws among the first m moves. -/
def Move.isDraw : Move → Bool
  | .draw _ => true
  | .send => false

def drawsIn (ts : List Move) (m : Nat) : Nat := (ts.take m).countP Move.isDraw

/-- **The order**, for any moves and any prover σ: two lists of draws that agree on the draws among the first t + 1
moves give the same first t + 1 messages. A message of the prover's is its reply to every message before it. -/
def OrderLaw : Prop := ∀ (ts : List Move) (σ : Execution.Strategy) (d d' : List Message) (t : Nat),
  d.take (drawsIn ts (t + 1)) = d'.take (drawsIn ts (t + 1)) →
  (chainMessages ts σ d).take (t + 1) = (chainMessages ts σ d').take (t + 1)

/-! ## Reading the messages and the coins, in order -/

/-- Reading values from the messages, one a message. -/
abbrev Replies := StateT (List Message) Option

/-- Reading values from the coins, one after another. -/
abbrev Draws := StateT Message Option

def Replies.next {X : Type} (f : Format X) : Replies X := fun
  | m :: ms => (f.codec.decode m).map (·, ms)
  | [] => none

def Draws.next {X : Type} (f : Format X) : Draws X := f.read

/-- n values, by one reader each. -/
def vectorM {m : Type → Type} [Monad m] {X : Type} (r : m X) : (n : Nat) → m (Fin n → X)
  | 0 => pure Fin.elim0
  | n + 1 => do
    let x ← r
    let v ← vectorM r n
    pure (prepend x v)

def listM {m : Type → Type} [Monad m] {X : Type} (r : m X) : (n : Nat) → m (List X)
  | 0 => pure []
  | n + 1 => do
    let x ← r
    let xs ← listM r n
    pure (x :: xs)

/-- What a reader reads from all of its input, leaving nothing. -/
def Replies.all {X : Type} (r : Replies X) (ms : List Message) : Option X :=
  match r ms with
  | some (x, []) => some x
  | _ => none

def Draws.all {X : Type} (r : Draws X) (m : Message) : Option X :=
  match r m with
  | some (x, []) => some x
  | _ => none

/-- **A verdict on coins and a response**: `accept` on what the draws and the messages read back as; one that does not
read is refused. -/
def decideBy {C R : Type} (readC : Draws C) (readR : Replies R) (accept : R → C → Bool) (drawn : Message)
    (ms : List Message) : Bool :=
  match readC.all drawn, readR.all ms with
  | some c, some r => accept r c
  | _, _ => false

/-- The draws before the prover's k-th message. -/
def drawsBeforeSend : List Move → Nat → Nat
  | [], _ => 0
  | .send :: _, 0 => 0
  | .send :: ts, k + 1 => drawsBeforeSend ts k
  | .draw _ :: ts, k => 1 + drawsBeforeSend ts k

/-- **Message k is fixed by the coins drawn before it**: of a family of messages written from coins c, at moves ts whose
draws are `draws c`, message k is the same for two coins of the given lengths whose draws agree before it. -/
def Causal {C : Type} (ts : List Move) (fit : C → Prop) (draws messages : C → List Message) : Prop :=
  ∀ c c' k, fit c → fit c' → (draws c).take (drawsBeforeSend ts k) = (draws c').take (drawsBeforeSend ts k) →
    (messages c)[k]? = (messages c')[k]?

/-- The messages before the first move at which `stop` holds; all of them where it holds at none. -/
def sentBefore : List Move → (Nat → Bool) → Nat
  | [], _ => 0
  | t :: ts, stop => if stop 0 then 0 else (if t.isDraw then 0 else 1) + sentBefore ts fun i => stop (i + 1)

end Constructions.FlockTyped
