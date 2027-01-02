module

public import constructions.FlockTyped.Replies

/-! The formats read back what they write, in front of anything (`Reads`), and the widths of what they write. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds

/-- The codecs write numbers and digests of their widths and read back what they write. -/
structure Codecs {E Digest : Type} (coin : Codec E) (numberBits : Nat) (digest : Codec Digest) (digestBits : Nat) : Prop where
  (long : ∀ e, (coin.encode e).length = numberBits)
  (back : ∀ e, coin.decode (coin.encode e) = some e)
  (longDigest : ∀ d, (digest.encode d).length = digestBits)
  (backDigest : ∀ d, digest.decode (digest.encode d) = some d)

/-- A reader, of bits or of messages, that reads x from the front of m ++ rest and leaves rest. -/
def Reads {B X : Type} (r : StateT (List B) Option X) (m : List B) (x : X) : Prop :=
  ∀ rest, r.run (m ++ rest) = some (x, rest)

theorem codec_back {V : Type} {f : Format V} {x : V} (reads : Reads (Draws.next f) (f.write x) x) :
    f.codec.decode (f.codec.encode x) = some x := by
  have h := reads []
  simp only [Draws.next, StateT.run, List.append_nil] at h
  simp [Format.codec, h]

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

/-! ## Readers -/

/-- **A reader that reads exactly k messages**, whatever they say. -/
def Takes {X : Type} (r : Replies X) (k : Nat) : Prop :=
  ∀ ms x rest, r ms = some (x, rest) → k ≤ ms.length ∧ rest = ms.drop k

section readers
variable {X Y : Type}

theorem bind_reads {r : Replies X} {g : X → Replies Y} {ms : List Message} {y : Y} {rest : List Message}
    (h : (r >>= g) ms = some (y, rest)) : ∃ x ms', r ms = some (x, ms') ∧ g x ms' = some (y, rest) := by
  cases e : r ms with
  | none => simp [bind, StateT.bind, e] at h
  | some p => exact ⟨p.1, p.2, rfl, by simpa [bind, StateT.bind, e] using h⟩

theorem pure_reads {x y : X} {ms rest : List Message} (h : (pure x : Replies X) ms = some (y, rest)) :
    x = y ∧ ms = rest := by
  simpa [pure, StateT.pure] using h

theorem next_reads {f : Format X} {ms : List Message} {x : X} {rest : List Message}
    (h : Replies.next f ms = some (x, rest)) : ∃ m, ms = m :: rest ∧ f.codec.decode m = some x := by
  cases ms with
  | nil => simp [Replies.next] at h
  | cons m ms =>
    simp only [Replies.next] at h
    cases e : f.codec.decode m with
    | none => simp [e] at h
    | some y => simp [e] at h; exact ⟨m, by rw [h.2], by rw [e, h.1]⟩

theorem takes_pure (x : X) : Takes (pure x : Replies X) 0 := fun _ _ _ h => by
  obtain ⟨_, rfl⟩ := pure_reads h; simp

theorem takes_bind {r : Replies X} {g : X → Replies Y} {a b : Nat} (hr : Takes r a) (hg : ∀ x, Takes (g x) b) :
    Takes (r >>= g) (a + b) := fun ms y rest h => by
  obtain ⟨x, ms', e₁, e₂⟩ := bind_reads h
  obtain ⟨l₁, rfl⟩ := hr _ _ _ e₁
  obtain ⟨l₂, rfl⟩ := hg x _ _ _ e₂
  simp only [List.length_drop, List.drop_drop] at l₂ ⊢
  exact ⟨by omega, trivial⟩

theorem takes_next (f : Format X) : Takes (Replies.next f) 1 := fun _ _ _ h => by
  obtain ⟨m, rfl, _⟩ := next_reads h; simp

theorem takes_vectorM {r : Replies X} {k : Nat} (h : Takes r k) : ∀ n, Takes (vectorM r n) (n * k)
  | 0 => by simpa [vectorM] using takes_pure _
  | n + 1 => by
    rw [vectorM, show (n + 1) * k = k + (n * k + 0) by rw [Nat.succ_mul, Nat.add_zero, Nat.add_comm]]
    exact takes_bind h fun _ => takes_bind (takes_vectorM h n) fun _ => takes_pure _

theorem takes_mapM {A : Type} (g : A → Replies X) (h : ∀ a, ∃ k, Takes (g a) k) :
    ∀ xs : List A, ∃ k, Takes (xs.mapM g) k
  | [] => ⟨0, by simpa using takes_pure _⟩
  | a :: xs => by
    obtain ⟨k, hk⟩ := h a
    obtain ⟨k', hk'⟩ := takes_mapM g h xs
    rw [List.mapM_cons]
    exact ⟨_, takes_bind hk fun _ => takes_bind hk' fun _ => takes_pure _⟩

/-- **A value read at message p** is its message's, the rest after it. -/
theorem next_drop {f : Format X} {ms : List Message} {p : Nat} {x : X} {rest : List Message}
    (h : Replies.next f (ms.drop p) = some (x, rest)) :
    rest = ms.drop (p + 1) ∧ (ms[p]?).bind f.codec.decode = some x := by
  obtain ⟨m, e, d⟩ := next_reads h
  refine ⟨?_, ?_⟩
  · have := congrArg List.tail e
    rw [List.tail_drop] at this
    exact this.symm
  · have := congrArg (·[0]?) e
    simp only [List.getElem?_drop, Nat.add_zero, List.getElem?_cons_zero] at this
    rw [this]; exact d

end readers

/-! ## Readers, one after another -/

section reads
variable {B X Y : Type}

theorem reads_pure (x : X) : Reads (pure x : StateT (List B) Option X) [] x := fun _ => rfl

/-- One reader, then another. -/
theorem reads_pairM {r : StateT (List B) Option X} {q : StateT (List B) Option Y} {m n : List B} {x : X} {y : Y}
    (a : Reads r m x) (b : Reads q n y) : Reads (do let x ← r; let y ← q; pure (x, y)) (m ++ n) (x, y) := fun rest => by
  simp [a _, b _]

theorem reads_via {r : StateT (List B) Option X} {m : List B} {x : X} {f : X → Y} {y : Y} (a : Reads r m x)
    (e : f x = y) :
    Reads (do pure (f (← r))) m y := fun rest => by
  simp [a _, e]

theorem reads_vectorM {r : StateT (List B) Option X} {w : X → List B} {ok : X → Prop}
    (each : ∀ x, ok x → Reads r (w x) x) : ∀ (n : Nat) (v : Fin n → X), (∀ i, ok (v i)) →
      Reads (vectorM r n) (List.ofFn fun i => w (v i)).flatten v
  | 0, v, _ => fun rest => by
    have : v = Fin.elim0 := funext fun i => i.elim0
    subst this
    rfl
  | n + 1, v, h => fun rest => by
    have tail := reads_vectorM each n (fun i => v i.succ) (fun i => h i.succ) rest
    have first := each (v 0) (h 0) ((List.ofFn fun i => w (v i.succ)).flatten ++ rest)
    simp only [vectorM, StateT.run_bind, List.ofFn_succ, List.flatten_cons, List.append_assoc, first, tail,
      StateT.run_pure, Option.bind_eq_bind, Option.bind_some, prepend_succ]
    rfl

/-- A list, value by value: its x-th by `r x`, from what `w x` wrote. -/
theorem reads_mapM_zip {A : Type} {r : A → StateT (List B) Option X} {w : A → X → List B} {ok : A → X → Prop} :
    ∀ (as : List A) (xs : List X), (∀ a ∈ as, ∀ x, ok a x → Reads (r a) (w a x) x) → xs.length = as.length →
      (∀ y ∈ as.zip xs, ok y.1 y.2) → Reads (as.mapM r) ((as.zip xs).flatMap fun y => w y.1 y.2) xs
  | [], [], _, _, _ => by simpa using reads_pure _
  | a :: as, x :: xs, each, l, h => fun rest => by
    simp only [List.zip_cons_cons, List.forall_mem_cons] at each h
    have first := each.1 x h.1 (((as.zip xs).flatMap fun y => w y.1 y.2) ++ rest)
    have tail := reads_mapM_zip as xs each.2 (by simpa using l) h.2 rest
    simp only [List.mapM_cons, List.zip_cons_cons, List.flatMap_cons, StateT.run_bind, List.append_assoc, first, tail,
      StateT.run_pure, Option.bind_eq_bind, Option.bind_some]
    rfl
  | [], _ :: _, _, l, _ | _ :: _, [], _, l, _ => by simp at l

/-- A reader of the messages that reads x from the front of ms ++ rest and leaves rest. -/
abbrev Replied {X : Type} (r : Replies X) (ms : List Message) (x : X) : Prop := Reads r ms x

theorem replied_next {f : Format X} {x : X} (a : Reads (Draws.next f) (f.write x) x) :
    Replied (Replies.next f) [f.write x] x := fun rest => by
  have a' := a []
  simp only [Draws.next, StateT.run, List.append_nil] at a'
  simp [Replies.next, StateT.run, Format.codec, a']

theorem Replied.all {r : Replies X} {ms : List Message} {x : X} (a : Replied r ms x) : r.all ms = some x := by
  have h := a []
  rw [List.append_nil] at h
  unfold Replies.all
  rw [show r ms = some (x, []) from h]

end reads

namespace Format
section
variable {X Y B : Type}

theorem pair_reads {f : Format X B} {g : Format Y B} {z : X × Y}
    (left : Reads f.parse (f.write z.1) z.1) (right : Reads g.parse (g.write z.2) z.2) :
    Reads (f.pair g).parse ((f.pair g).write z) z := by
  rw [parse_pair,write_pair]
  exact reads_pairM left right

theorem map_reads {f : Format X B} {pack : X → Y} {back : Y → X} {y : Y}
    (eq : pack (back y) = y) (read : Reads f.parse (f.write (back y)) (back y)) :
    Reads (f.map pack back).parse ((f.map pack back).write y) y := by
  rw [parse_map,write_map]
  exact reads_via read eq

theorem frame_reads {f : Format X} {x : X} (h : Reads (Draws.next f) (f.write x) x) :
    Reads f.frame.parse (f.frame.write x) x := replied_next h

theorem frames_reads {f : Format X} (each : ∀ x, Reads (Draws.next f) (f.write x) x)
    {n : Nat} {v : Fin n → X} : Reads (f.frames n).parse ((f.frames n).write v) v := by
  have h := reads_vectorM (w := fun x => [f.write x]) (ok := fun _ => True)
    (r := Replies.next f) (fun x _ => replied_next (each x)) n v (fun _ => trivial)
  rw [Format.flatten_ofFn_single] at h
  exact h
end

end Format
end Constructions.FlockTyped
