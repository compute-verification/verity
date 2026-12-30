import Proofs.Constructions.FlockTyped.DrawsBack

/-! The response read back from its messages: each format reads back what it writes, in front of anything
(`Reads`), so each reader of `Conversation.lean` reads one message a value (`Replied`), and `readSession` reads the
response of the schedule's lengths back from `sessionMessages` (`readSession_back`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds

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
    (a : Reads (Draws.next f) (f.write (back y)) (back y)) : Reads (Draws.next (f.map into back)) ((f.map into back).write y) y :=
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

/-! ## One message a value -/

/-- A reader of the messages that reads x from the front of ms ++ rest and leaves rest. -/
def Replied {X : Type} (r : Replies X) (ms : List Message) (x : X) : Prop := ∀ rest, r.run (ms ++ rest) = some (x, rest)

section said
variable {X Y : Type}

theorem replied_next {f : Format X} {x : X} (a : Reads (Draws.next f) (f.write x) x) :
    Replied (Replies.next f) [f.write x] x := fun rest => by
  have a' := a []
  simp only [Draws.next, StateT.run, List.append_nil] at a'
  simp [Replies.next, StateT.run, Format.codec, a']

theorem replied_bind {r : Replies X} {f : X → Replies Y} {m₁ m₂ : List Message} {x : X} {y : Y} (a : Replied r m₁ x)
    (b : Replied (f x) m₂ y) : Replied (r >>= f) (m₁ ++ m₂) y := fun rest => by
  rw [StateT.run_bind, List.append_assoc, a]
  exact b rest

theorem replied_pure (x : X) : Replied (pure x : Replies X) [] x := fun _ => rfl

theorem replied_vectorM (r : Replies X) (w : X → Message) (each : ∀ x, Replied r [w x] x) :
    ∀ (n : Nat) (v : Fin n → X), Replied (vectorM r n) (List.ofFn fun i => w (v i)) v
  | 0, v => fun rest => by
    have : v = Fin.elim0 := funext fun i => i.elim0
    subst this
    rfl
  | n + 1, v => fun rest => by
    have tail := replied_vectorM r w each n (fun i => v i.succ) rest
    have first := each (v 0) ((List.ofFn fun i => w (v i.succ)) ++ rest)
    have e : Fin.cases (motive := fun _ => X) (v 0) (fun i => v i.succ) = v :=
      funext fun i => by cases i using Fin.cases <;> rfl
    simp only [vectorM, StateT.run_bind, List.ofFn_succ, List.cons_append, StateT.run_pure, Option.bind_eq_bind]
    simp only [List.singleton_append] at first
    rw [first]
    simp [tail, e]

theorem replied_listM (r : Replies X) (w : X → Message) (each : ∀ x, Replied r [w x] x) :
    ∀ (xs : List X), Replied (listM r xs.length) (xs.map w) xs
  | [] => replied_pure _
  | x :: xs => fun rest => by
    have tail := replied_listM r w each xs rest
    have first := each x ((xs.map w) ++ rest)
    simp only [List.singleton_append] at first
    simp only [listM, List.length_cons, StateT.run_bind, List.map_cons, List.cons_append, first, tail,
      StateT.run_pure, Option.bind_eq_bind, Option.bind_some]
    rfl

theorem replied_mapM {F : Type} (body : Nat → Replies F) (w : F → List Message) :
    ∀ (fs : List F) (k : Nat), (∀ i (h : i < fs.length), Replied (body (k + i)) (w fs[i]) fs[i]) →
      Replied ((List.range' k fs.length).mapM body) (fs.flatMap w) fs
  | [], _, _ => replied_pure _
  | f :: fs, k, each => fun rest' => by
    have first := each 0 (by simp) ((fs.flatMap w) ++ rest')
    simp only [Nat.add_zero, List.getElem_cons_zero] at first
    have tail := replied_mapM body w fs (k + 1) (fun i h => by
      have := each (i + 1) (by simp; omega)
      simpa [Nat.add_assoc, Nat.add_comm 1] using this) rest'
    simp only [List.length_cons, List.range'_succ, List.mapM_cons, List.flatMap_cons, StateT.run_bind,
      List.append_assoc, first, tail, StateT.run_pure, Option.bind_eq_bind, Option.bind_some]
    rfl

/-- `replied_mapM` where each value's messages read its index. -/
theorem replied_mapM_idx {F : Type} (body : Nat → Replies F) (w : Nat → F → List Message) :
    ∀ (fs : List F) (k : Nat), (∀ i (h : i < fs.length), Replied (body (k + i)) (w (k + i) fs[i]) fs[i]) →
      Replied ((List.range' k fs.length).mapM body) ((fs.zipIdx k).flatMap fun p => w p.2 p.1) fs
  | [], _, _ => replied_pure _
  | f :: fs, k, each => fun rest' => by
    have first := each 0 (by simp) (((fs.zipIdx (k + 1)).flatMap fun p => w p.2 p.1) ++ rest')
    simp only [Nat.add_zero, List.getElem_cons_zero] at first
    have tail := replied_mapM_idx body w fs (k + 1) (fun i h => by
      have := each (i + 1) (by simp; omega)
      simpa [Nat.add_assoc, Nat.add_comm 1] using this) rest'
    simp only [List.length_cons, List.range'_succ, List.mapM_cons, List.zipIdx_cons, List.flatMap_cons,
      StateT.run_bind, List.append_assoc, first, tail, StateT.run_pure, Option.bind_eq_bind, Option.bind_some]
    rfl

theorem Replied.all {r : Replies X} {ms : List Message} {x : X} (a : Replied r ms x) : r.all ms = some x := by
  have h := a []
  rw [List.append_nil] at h
  unfold Replies.all
  rw [show r ms = some (x, []) from h]

end said

end Constructions.FlockTyped
