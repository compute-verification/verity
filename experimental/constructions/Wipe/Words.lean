import constructions.Wipe.Protocol

/-! Numbers and records read back from the wire. -/
set_option autoImplicit false
namespace Constructions.Wipe
open Verity Rounds

theorem length_word (w n : Nat) : (word w n).length = w := by simp [word]

theorem unword_word : ∀ (w n : Nat), n < 2^w → unword (word w n) = n
  | 0, n, h => by simp at h; subst h; rfl
  | w+1, n, h => by
    have ih := unword_word w (n / 2) (by rw [Nat.pow_succ] at h; omega)
    have tail : word (w+1) n = n.testBit 0 :: word w (n / 2) := by
      simp [word,List.range_succ_eq_map,Function.comp_def,Nat.testBit_succ]
    rw [tail]
    change 2 * unword (word w (n/2)) + _ = n
    rw [ih,Nat.testBit_zero]
    rcases Nat.mod_two_eq_zero_or_one n with e | e <;> simp [e] <;> omega

theorem take_word (w n : Nat) (m : Message) : (word w n ++ m).take w = word w n :=
  List.take_left' (length_word w n)

theorem drop_word (w n : Nat) (m : Message) : (word w n ++ m).drop w = m :=
  List.drop_left' (length_word w n)

theorem pairs_words (mark : Message) : ∀ times : List (Nat × Nat), (∀ st ∈ times, st.1 < 2^64 ∧ st.2 < 2^64) →
    pairs times.length (times.flatMap (fun st => word 64 st.1 ++ word 64 st.2) ++ mark) = (times, mark)
  | [], _ => rfl
  | st :: times, small => by
    have ih := pairs_words mark times fun st m => small st (List.mem_cons_of_mem _ m)
    obtain ⟨h1,h2⟩ := small st List.mem_cons_self
    have next : ∀ m : Message, m.drop 128 = (m.drop 64).drop 64 := fun m => by rw [List.drop_drop]
    simp only [List.length_cons,pairs,List.flatMap_cons,List.append_assoc,next,take_word,drop_word,ih,
      unword_word 64 _ h1,unword_word 64 _ h2]

/-- **A record is read back from its message** when its times and its count of reads fit their words. -/
theorem read_message (r : Record) (fill : r.fillEnd < 2^64) (count : r.times.length < 2^64)
    (small : ∀ st ∈ r.times, st.1 < 2^64 ∧ st.2 < 2^64) : Record.read r.message = some r := by
  have next : ∀ m : Message, m.drop 128 = (m.drop 64).drop 64 := fun m => by rw [List.drop_drop]
  simp only [Record.message,Record.read,List.append_assoc,next,take_word,drop_word,unword_word 64 _ fill,
    unword_word 64 _ count,pairs_words r.mark r.times small]

end Constructions.Wipe
