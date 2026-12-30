import constructions.FlockTyped.Conversation
import Mathlib

/-! The formats read back what they write, in front of anything (`Reads`), and the widths of what they write. -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds

/-- A reader, of bits or of messages, that reads x from the front of m ++ rest and leaves rest. -/
def Reads {B X : Type} (r : StateT (List B) Option X) (m : List B) (x : X) : Prop :=
  ∀ rest, r.run (m ++ rest) = some (x, rest)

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
    simp [Draws.next, Format.number, Format.fixed, long, back, StateT.run, List.take_left' (long e),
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

theorem reads_number' (e : E) (rest : Message) :
    (Draws.next (Format.number coin numberBits)).run ((Format.number coin numberBits).write e ++ rest) =
      some (e, rest) :=
  reads_number coin numberBits long back e rest

theorem reads_count (xs : List E) (n : Nat) (len : xs.length = n) (rest : Message) :
    (Draws.next (Format.count (Format.number coin numberBits) n)).run
      ((Format.count (Format.number coin numberBits) xs.length).write xs ++ rest) = some (xs, rest) := by
  subst len; exact reads_next_count _ (reads_number coin numberBits long back) xs rest

theorem reads_vector (n : Nat) (v : Fin n → E) (rest : Message) :
    (Draws.next (Format.vector (Format.number coin numberBits) n)).run
      ((Format.vector (Format.number coin numberBits) n).write v ++ rest) = some (v, rest) :=
  reads_next_vector _ (reads_number coin numberBits long back) n v rest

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
  simp only [Format.list, List.append_assoc, List.cons_append, readLength_replicate, Option.bind_some]
  exact c

theorem reads_bit (b : Bool) : Reads (Draws.next Format.bit) (Format.bit.write b) b := fun _ => rfl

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

theorem length_countWrite (n : Nat) (xs : List E) :
    ((Format.count num n).write xs).length = xs.length * numberBits := by
  show (xs.map (num).write).flatten.length = _
  induction xs with
  | nil => simp
  | cons x xs ih => simp only [List.map_cons, List.flatten_cons, List.length_append, ih,
      length_number coin numberBits long, List.length_cons, Nat.succ_mul]; omega

theorem length_wide (w : Wide E) : ((num).wide.write w).length = 2 * numberBits := by
  show ((num).write w.c0 ++ (num).write w.c1).length = _
  rw [List.length_append, length_number coin numberBits long, length_number coin numberBits long]; omega

end widths

end Constructions.FlockTyped
