import evidence.Examples.TwoProducts.ExchangeProofs

/-! What the supplied outer proof has to establish. This statement uses
    an explicit candidate opening, and assumes no extraction or privacy. -/
set_option autoImplicit false
namespace Demo
open Rounds
variable {Y : Type} {w : Nat} (f : Triple → Triple → Y × Digest w)

set_option maxHeartbeats 600000
/-- For this fixed shape the compiler always constructs a concealed argument. -/
def concealed (commit : Recursion.Commit) :=
  ((normalize (finish (digestRound f))).conceal .blind commit).toOption.get (by rfl)

theorem opening_iff (commit : Recursion.Commit) (x c : Triple) (d : Digest w)
    (blind tag : Message) :
    (concealed f commit).check [pack x, pack c, tag] [encode d, blind] = true ↔
      commit 0 (encode d) blind = tag ∧ d = (f x c).2 := by
  let fixed := normalize (finish (digestRound f))
  change (fixed.openTranscript commit [pack x, pack c, tag] [encode d, blind]).any
    fixed.decide = true ↔ _
  have restored : fixed.openTranscript commit [pack x, pack c, tag] [encode d, blind] =
      if commit 0 (encode d) blind == tag then some [pack x, pack c, encode d] else none := by
    change (do
      let body ← (if commit 0 (encode d) blind == tag then
        some [encode d] else none).map (pack c :: ·)
      pure ([pack x] ++ body)) = _
    split <;> rfl
  rw [restored]
  split
  · rename_i h
    rw [beq_iff_eq] at h
    rw [and_iff_right h]
    exact normalized_iff f x c d
  · rename_i h
    simp [show commit 0 (encode d) blind ≠ tag from fun eq => h (beq_iff_eq.mpr eq)]

end Demo
