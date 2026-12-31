module

public import constructions.FlockTyped.MaskedConversation
public import verity.circuits.Combinators
public import verity.circuits.Serialization

/-! One whole reply containing a list of fixed-width fields. A message of
length n(w+1)+1 can only contain n fields. This determines the circuit
shape before inspecting a single bit, even for a malicious reply. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Frame
open Verity Verity.Circuit Rounds
open Shape (axis prod batch)
open scoped Program

local notation "Bit" => (axis 1)

def step : Program BoolGate ((Bit).sum Bit) ((Bit).sum Bit) :=
  program (ok, b) do
    let keep ← Program.binary BoolGate.and (ok, b)
    return (keep, keep)

/-- The delimiter is the first port. The next n ports must all be set. -/
def header (n : Nat) : Program BoolGate ((Bit).sum (prod (axis n) Bit)) Bit :=
  program (stop, bits) do
    let init ← Program.prim BoolGate.not stop
    let (ok, unused) ← (Program.scan n step :
      Program BoolGate (batch n Bit Bit) ((Bit).sum (prod (axis n) Bit))) (init, bits)
    return ok

def checkHeader (bits : List Bool) (stop : Bool) : Bool :=
  (header bits.length).run @BoolGate.eval id
    (Sum.elim (fun _ => stop) fun (i,_) => bits.get i) 0

theorem checkHeader_eq (bits : List Bool) (stop : Bool) :
    checkHeader bits stop = bits.foldl (· && ·) (!stop) := by
  have scan := Program.run_scan_foldl (eval := @BoolGate.eval) (test := id)
    step (fun b : Bool => fun _ : Fin 1 => b) (fun b : Bool => fun _ : Fin 1 => b) (· && ·)
    (by
      intro s b
      funext i
      simp only [step, Program.run_let, Program.run_ret, Program.inputs_pair,
        Program.inputs_left, Program.inputs_right, Program.inputs_id]
      simp [Program.binary, Program.run_seq, Program.run_ret,
        Program.feed, Program.run_prim, BoolGate.eval]) bits (!stop)
  unfold checkHeader header
  erw [Program.run_let, Program.run_let, Program.run_ret, Program.run_prim]
  erw [Program.inputs_pair, Program.inputs_right, Program.inputs_left]
  simp only [Program.inputs_left, Program.inputs_right, Program.inputs_id, Sum.elim_inl,
    Sum.elim_inr, BoolGate.eval]
  exact congrFun scan 0

def payload (n : Nat) (m : Message) : Option Message :=
  match m.drop n with
  | [] => none
  | b :: rest => if checkHeader (m.take n) b then some rest else none

theorem checkHeader_cons (b : Bool) (xs : Message) (stop : Bool) :
    checkHeader (b :: xs) stop = (b && checkHeader xs stop) := by
  have h : xs.foldl (· && ·) false = false := by
    induction xs <;> simp_all
  cases b <;> simp [checkHeader_eq, h]

theorem payload_eq (n : Nat) (m rest : Message) :
    payload n m = some rest ↔ Format.readLength m = some (n, rest) := by
  induction n generalizing m with
  | zero =>
    cases m with
    | nil => simp [payload, Format.readLength]
    | cons b m => cases b <;> simp [payload, checkHeader_eq, Format.readLength]
  | succ n ih =>
    cases m with
    | nil => simp [payload, Format.readLength]
    | cons b m =>
      cases b
      · simp [payload, Format.readLength, checkHeader_cons]
        split <;> simp
      · simpa [payload, checkHeader_cons, Format.readLength] using ih m

variable {X : Type} (codec : Codec X) (width : Nat)

theorem length_of_fields (n : Nat) (m : Message) (xs : List X)
    (h : Format.readCount (.fixed codec width) n m = some (xs, [])) :
    m.length = n * width := by
  induction n generalizing m xs with
  | zero => simp [Format.readCount] at h; simp [h.2]
  | succ n ih =>
    simp only [Format.readCount, Format.fixed] at h
    split at h
    · simp only [Option.bind_eq_some_iff, Option.map_eq_some_iff] at h
      obtain ⟨_, ⟨_, _, rfl⟩, ys, e, h⟩ := h
      cases ys
      cases h
      have len := ih _ _ e
      rw [List.length_drop] at len
      rw [Nat.succ_mul]
      omega
    · contradiction

theorem length_of_header (m rest : Message) (n : Nat)
    (h : Format.readLength m = some (n, rest)) : m.length = n + 1 + rest.length := by
  induction m generalizing n with
  | nil => contradiction
  | cons b m ih =>
    cases b
    · cases h; simp [Nat.add_comm]
    · simp only [Format.readLength, Option.map_eq_some_iff] at h
      obtain ⟨⟨k,r⟩, e, eq⟩ := h
      cases eq
      simp [ih _ e, Nat.add_comm, Nat.add_left_comm]

def decode (m : Message) : Option (List X) :=
  let n := (m.length - 1) / (width + 1)
  (payload n m).bind (Format.count (.fixed codec width) n).codec.decode

theorem complete_iff {Y : Type} (f : Format Y) (m : Message) (x : Y) :
    f.codec.decode m = some x ↔ f.read m = some (x, []) := by
  unfold Format.codec
  dsimp only
  split <;> grind

/-- Exact on every message, including zero-width fields and failed decodes. -/
theorem decode_eq (m : Message) :
    decode codec width m = (Format.list (.fixed codec width)).codec.decode m := by
  apply Option.ext
  intro xs
  simp only [decode, Option.bind_eq_some_iff, complete_iff, payload_eq, Format.list, Format.count]
  constructor
  · rintro ⟨rest, h, e⟩
    exact ⟨(_, rest), h, e⟩
  · rintro ⟨⟨n, rest⟩, h, e⟩
    have len := length_of_header m rest n h
    have fields := length_of_fields codec width n rest xs e
    have size : m.length - 1 = n * (width + 1) := by rw [Nat.mul_succ]; omega
    rw [size, Nat.mul_div_cancel _ (by omega)]
    exact ⟨rest, h, e⟩


/-- Linear evaluation of the header without repeated list indexing. -/
def foldHeader (bits : Message) (stop : Bool) := bits.foldl (· && ·) (!stop)

@[csimp] theorem checkHeader_fold : checkHeader = foldHeader := funext fun bits => funext (checkHeader_eq bits)

/-- Only for a complete reply. A nested list has a different boundary. -/
def whole : Format (List X) where
  write := (Format.list (.fixed codec width)).write
  read m := (decode codec width m).map (·, [])

theorem next_eq :
    Replies.next (whole codec width) = Replies.next (.list (.fixed codec width)) := by
  funext ms
  cases ms with
  | nil => rfl
  | cons m ms =>
    have eq : (whole codec width).codec.decode m =
        (Format.list (.fixed codec width)).codec.decode m := by
      apply Option.ext
      intro xs
      rw [complete_iff]
      simp [whole, decode_eq]
    simp only [Replies.next, eq]

variable {E D : Type} (number : Codec E) (bits : Nat) (digest : Codec D) (digestBits : Nat)
  (S : Constraints)

theorem plain_eq :
    (sessionPhase number bits digest digestBits S (whole digest digestBits)).reply =
      readSession number bits digest digestBits S := by
  delta readSession sessionPhase twicePhase
  simp only [Phase.reply, next_eq]

theorem masked_eq :
    (maskedSessionPhase number bits digest digestBits S (whole digest digestBits)).reply =
      readMaskedSession number bits digest digestBits S := by
  delta readMaskedSession maskedSessionPhase twicePhase
  simp only [Phase.reply, next_eq]

end Constructions.FlockTyped.Frame
