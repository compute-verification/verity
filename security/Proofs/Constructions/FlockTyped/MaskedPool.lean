module

public import Proofs.Constructions.FlockTyped.OpeningCarried
public import Proofs.Constructions.FlockTyped.OpeningRecovery
public import Proofs.Constructions.FlockTyped.ReplyFormats
import Proofs.Constructions.FlockTyped.OpeningAsk

/-! Locating masked entries and recovering the shared first word. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Common

variable {F Digest : Type} {S : Constraints}

/-- Rows from one repetition, using the same layout as the verifier. -/
def maskedRepEntries (low : F → ℕ) (root : List Digest) (k : MaskedCoins F S)
    (u : MaskedResponse Digest F S) (o : MaskedOpenings Digest F) : List (Entry Digest) :=
  entries (checkedLevels low (hiddenSchedule S.m) root (u.covered.opening.folds.map (·.cap)) k.plain.opening) o.table

/-- The entries available to extraction. This needs no pads, witness
or computation of the front. A failed parse supplies no entries. -/
def maskedEntries (low : F → ℕ) (c : MaskedSessionCoins F S)
    (answer : Option (MaskedSessionResponse Digest F S)) : List (Entry Digest) :=
  match answer with
  | none => []
  | some r =>
    maskedRepEntries low r.root c.first r.first r.openings.1 ++
      maskedRepEntries low r.root c.second r.second r.openings.2

/-- A parsed entry uses the cap sent in the preceding fold, or the
shared root at zero. Even a malformed path is indexed by an actual query. -/
theorem masked_rep_entry [OfNat F 0] (low : F → ℕ) (root : List Digest) (k : MaskedCoins F S)
    (u : MaskedResponse Digest F S) (o : MaskedOpenings Digest F)
    (fit : k.Fit) (shape : u.covered.opening.Shaped S.m)
    (e : Entry Digest) (mem : e ∈ maskedRepEntries low root k u o) :
    let lv := (hiddenSchedule S.m).getD e.level noLevel
    e.cap = (root :: u.covered.opening.folds.map (·.cap)).getD e.level [] ∧
      e.lv = lv ∧ e.pos < 2 ^ lv.d := by
  obtain ⟨_, lv, cp⟩ := checked_entry low _ _ _ _ _ mem
  have member := checked_position low (hiddenSchedule S.m) root u.covered.opening.folds k.plain.opening o.table
    (by simp [hiddenSchedule_length, shape.2.1]) fit.1.2.1 mem
  exact ⟨cp, lv, positions_lt low _ _ _ member⟩

/-- Every level-zero entry in a parsed session is at a position of
the shared first word, regardless of which repetition supplied it. -/
theorem masked_first_entry [OfNat F 0] (low : F → ℕ) (c : MaskedSessionCoins F S) (r : MaskedSessionResponse Digest F S)
    (fit : c.Fit)
    (shaped : r.first.covered.opening.Shaped S.m ∧ r.second.covered.opening.Shaped S.m)
    (e : Entry Digest) (mem : e ∈ maskedEntries low c (some r)) (zero : e.level = 0) :
    let lv := (hiddenSchedule S.m).getD 0 noLevel
    e.cap = r.root ∧ e.lv = lv ∧ e.pos < 2 ^ lv.d := by
  have one (k : MaskedCoins F S) (u : MaskedResponse Digest F S) (o : MaskedOpenings Digest F)
      (fk : k.Fit) (su : u.covered.opening.Shaped S.m)
      (inRep : e ∈ maskedRepEntries low r.root k u o) :
      e.cap = r.root ∧ e.lv = (hiddenSchedule S.m).getD 0 noLevel ∧
        e.pos < 2 ^ ((hiddenSchedule S.m).getD 0 noLevel).d := by
    have info := masked_rep_entry low r.root k u o fk su e inRep
    rw [zero] at info
    exact info
  rcases List.mem_append.mp mem with h | h
  · exact one c.first r.first r.openings.1 fit.1 shaped.1 h
  · exact one c.second r.second r.openings.2 fit.2 shaped.2 h

end Constructions.FlockTyped
