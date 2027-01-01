module

public import constructions.FlockTyped.Conversation

/-! The formats read back what they write, in front of anything (`Reads`), and the widths of what they write. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds

/-- A reader, of bits or of messages, that reads x from the front of m ++ rest and leaves rest. -/
def Reads {B X : Type} (r : StateT (List B) Option X) (m : List B) (x : X) : Prop :=
  ∀ rest, r.run (m ++ rest) = some (x, rest)

theorem codec_back {V : Type} {f : Format V} {x : V} (reads : Reads (Draws.next f) (f.write x) x) :
    f.codec.decode (f.codec.encode x) = some x := by
  have h := reads []
  simp only [Draws.next, StateT.run, List.append_nil] at h
  simp [Format.codec, h]

theorem Codecs.of_formats {E D : Type} (number : Format E) (digest : Format D) (w n : Nat)
    (long : ∀ e, (number.write e).length = w)
    (back : ∀ e, Reads (Draws.next number) (number.write e) e)
    (longDigest : ∀ d, (digest.write d).length = n)
    (backDigest : ∀ d, Reads (Draws.next digest) (digest.write d) d) :
    Codecs number.codec w digest.codec n :=
  ⟨long, fun e => codec_back (back e), longDigest, fun d => codec_back (backDigest d)⟩

theorem prepend_succ {X : Type} {n : Nat} (v : Fin (n + 1) → X) : prepend (v 0) (fun i => v i.succ) = v :=
  funext fun ⟨i, _⟩ => by cases i <;> rfl

/-! ## The formats read back what they write -/

section formats
variable {E : Type} (coin : Codec E) (numberBits : Nat)
  (long : ∀ e, (coin.encode e).length = numberBits) (back : ∀ e, coin.decode (coin.encode e) = some e)
include long back

theorem reads_number (e : E) :
    Reads (Draws.next (Format.number coin numberBits)) ((Format.number coin numberBits).write e) e :=
  fun rest => by
    simp [Draws.next, Format.number, Format.fixed, Frame.splitField_eq, long, back, StateT.run, List.take_left' (long e),
      List.drop_left' (long e)]

omit long back in
theorem reads_next_vector {X : Type} (f : Format X) (each : ∀ x, Reads (Draws.next f) (f.write x) x) :
    ∀ (n : Nat) (v : Fin n → X), Reads (Draws.next (Format.vector f n)) ((Format.vector f n).write v) v
  | 0, v => fun rest => by
    have : v = Fin.elim0 := funext fun i => i.elim0
    subst this; rfl
  | n + 1, v => fun rest => by
    have first := each (v 0) ((Format.writeVector f n fun i => v i.succ) ++ rest)
    have tail := reads_next_vector f each n (fun i => v i.succ) rest
    simp only [Draws.next, StateT.run] at first tail ⊢
    simp only [Format.vector, Format.writeVector, Format.readVector, List.append_assoc, first, Option.bind_some]
    simp only [Format.vector] at tail
    rw [tail]
    simp [prepend_succ]

omit long back in
theorem reads_next_count {X : Type} (f : Format X) (each : ∀ x, Reads (Draws.next f) (f.write x) x) :
    ∀ (xs : List X), Reads (Draws.next (Format.count f xs.length)) ((Format.count f xs.length).write xs) xs
  | [] => fun rest => rfl
  | x :: xs => fun rest => by
    have first := each x ((xs.map f.write).flatten ++ rest)
    have tail := reads_next_count f each xs rest
    simp only [Draws.next, StateT.run, Format.count] at first tail ⊢
    simp only [List.length_cons, Format.readCount, List.map_cons, List.flatten_cons, List.append_assoc, first,
      Option.bind_some, tail, Option.map_some]

theorem reads_wide (w : Wide E) : Reads (Draws.next (Format.number coin numberBits).wide)
    ((Format.number coin numberBits).wide.write w) w := fun rest => by
  have a := reads_number coin numberBits long back w.c0 ((Format.number coin numberBits).write w.c1 ++ rest)
  have b := reads_number coin numberBits long back w.c1 rest
  simp only [Draws.next, StateT.run] at a b ⊢
  simp [Format.wide, Format.map, Format.pair, List.append_assoc, a, b]

end formats

section formats
variable {X Y : Type}

theorem reads_pair {f : Format X} {g : Format Y} {x : X} {y : Y} (a : Reads (Draws.next f) (f.write x) x)
    (b : Reads (Draws.next g) (g.write y) y) : Reads (Draws.next (f.pair g)) ((f.pair g).write (x, y)) (x, y) :=
  fun rest => by
    have a' := a (g.write y ++ rest)
    have b' := b rest
    simp only [Draws.next, StateT.run] at a' b' ⊢
    simp [Format.pair, List.append_assoc, a', b']

theorem reads_map {f : Format X} (into : X → Y) (back : Y → X) {y : Y} (e : into (back y) = y)
    (a : Reads (Draws.next f) (f.write (back y)) (back y)) :
    Reads (Draws.next (f.map into back)) ((f.map into back).write y) y :=
  fun rest => by
    have a' := a rest
    simp only [Draws.next, StateT.run] at a' ⊢
    simp [Format.map, a', e]

theorem readLength_replicate : ∀ (n : Nat) (rest : Message),
    Format.readLength (List.replicate n true ++ false :: rest) = some (n, rest)
  | 0, _ => rfl
  | n + 1, rest => by simp [List.replicate_succ, Format.readLength, readLength_replicate n rest]

theorem reads_list (f : Format X) (each : ∀ x, Reads (Draws.next f) (f.write x) x) (xs : List X) :
    Reads (Draws.next (Format.list f)) ((Format.list f).write xs) xs := fun rest => by
  have c := reads_next_count f each xs rest
  simp only [Draws.next, StateT.run, Format.count] at c ⊢
  simp only [Format.list, Format.frame_read, List.append_assoc, List.cons_append, readLength_replicate, Option.bind_some]
  exact c

theorem reads_bit (b : Bool) : Reads (Draws.next Format.bit) (Format.bit.write b) b :=
  reads_number Codec.bit 1 (fun _ => rfl) (fun _ => rfl) b

theorem reads_fixedList {c : Codec X} {w : Nat}
    (each : ∀ x, Reads (Draws.next (Format.fixed c w)) ((Format.fixed c w).write x) x) (xs : List X) :
    Reads (Draws.next (Format.fixedList c w)) ((Format.fixedList c w).write xs) xs := by
  rw [Format.fixedList, Format.fields_eq]
  exact reads_list _ each xs

theorem reads_bits (xs : List Bool) : Reads (Draws.next Format.bits) (Format.bits.write xs) xs := by
  rw [Format.bits_eq]
  exact reads_list _ reads_bit xs

theorem reads_word (w : Word) : Reads (Draws.next Format.word) (Format.word.write w) w :=
  reads_next_vector _ reads_bit 128 w

end formats

/-! ## The widths of what is written -/

theorem length_writeVector {X : Type} (f : Format X) (w : Nat) (each : ∀ x, (f.write x).length = w) :
    ∀ n (v : Fin n → X), (Format.writeVector f n v).length = n * w
  | 0, _ => by simp [Format.writeVector]
  | n + 1, v => by
    rw [Format.writeVector, List.length_append, each, length_writeVector f w each n, Nat.succ_mul, Nat.add_comm]

section widths
variable {E : Type} (coin : Codec E) (numberBits : Nat) (long : ∀ e, (coin.encode e).length = numberBits)
include long

local notation "num" => Format.number coin numberBits

theorem length_number (e : E) : ((num).write e).length = numberBits := long e

theorem length_vector (n : Nat) (v : Fin n → E) : ((Format.vector num n).write v).length = n * numberBits :=
  length_writeVector _ _ (length_number coin numberBits long) n v

theorem length_wide (w : Wide E) : ((num).wide.write w).length = 2 * numberBits := by
  show ((num).write w.c0 ++ (num).write w.c1).length = _
  rw [List.length_append, length_number coin numberBits long, length_number coin numberBits long]; omega

end widths

end Constructions.FlockTyped
