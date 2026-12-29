import constructions.Wipe.Protocol

/-! A record read back from the wire. -/
set_option autoImplicit false
namespace Constructions.Wipe
open Verity Rounds Constructions.Common

theorem pairs_words (mark : Message) : ∀ times : List (Nat × Nat), (∀ st ∈ times, st.1 < 2^64 ∧ st.2 < 2^64) →
    pairs times.length (times.flatMap (fun st => word 64 st.1 ++ word 64 st.2) ++ mark) = (times, mark)
  | [], _ => rfl
  | st :: times, small => by
    have ih := pairs_words mark times fun st m => small st (List.mem_cons_of_mem _ m)
    obtain ⟨h1,h2⟩ := small st List.mem_cons_self
    have next : ∀ m : Message, m.drop 128 = (m.drop 64).drop 64 := fun m => by rw [List.drop_drop]
    simp only [List.length_cons,pairs,List.flatMap_cons,List.append_assoc,next,take_word,drop_word,ih,
      unword_word h1,unword_word h2]

/-- **A record is read back from its message** when its times and its count of reads fit their words. -/
theorem read_message (r : Record) (fill : r.fillEnd < 2^64) (count : r.times.length < 2^64)
    (small : ∀ st ∈ r.times, st.1 < 2^64 ∧ st.2 < 2^64) : Record.read r.message = some r := by
  have next : ∀ m : Message, m.drop 128 = (m.drop 64).drop 64 := fun m => by rw [List.drop_drop]
  simp only [Record.message,Record.read,List.append_assoc,next,take_word,drop_word,unword_word fill,
    unword_word count,pairs_words r.mark r.times small]

end Constructions.Wipe
