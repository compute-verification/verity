module

public import Proofs.Constructions.FlockTyped.OpeningCausal
public import Proofs.Constructions.FlockTyped.MaskedDrawsBack

/-! The masked response read back from its messages: `readMaskedSession` reads back `maskedSessionMessages` of every
response whose masked openings have the masked schedule's shape (`readMaskedSession_back`), and the masked session's
answer has that shape at coins of the deployed lengths (`maskedResponse_shaped`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds

/-- **The masked response read back from its messages**, where both masked openings have the masked schedule's
shape. -/
theorem readMaskedSession_back {E Digest : Type} (coin : Codec E) (numberBits : Nat) (digest : Codec Digest)
    (digestBits : Nat) (long : ∀ e, (coin.encode e).length = numberBits) (back : ∀ e, coin.decode (coin.encode e) =
    some e)
    (longDigest : ∀ d, (digest.encode d).length = digestBits) (backDigest : ∀ d, digest.decode (digest.encode d) = some
    d)
    (S : Constraints) (r : MaskedSessionResponse Digest E S) (s₁ : r.first.covered.opening.Shaped S.m)
    (s₂ : r.second.covered.opening.Shaped S.m) :
    (readMaskedSession coin numberBits digest digestBits S).all (maskedSessionMessages coin numberBits digest digestBits S r) =
      some r :=
  (Phase.replied _ (maskedSessionPhase_backs coin numberBits digest digestBits long back True
    (fun _ => reads_number digest digestBits longDigest backDigest) S) _ ((maskedSessionPhase_shaped ..).mpr ⟨s₁,
    s₂⟩)).all

/-! ## The masked session's answer has the shape -/

section shape
variable {E Digest : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] [DecidableEq E]
  [Inhabited Digest] (ω : Nat → E) (node : Digest → Digest → Digest)
  (leaf : List Word → List Bool → Digest) (low : E → Nat) (saltBits : Nat) (pack : Word → E) (unpack : E → Word)

omit [DecidableEq E] in
/-- **The masked opening has the masked schedule's shape**, at coins of its lengths. -/
theorem hiddenOpening_shaped (S : Constraints) (w : Witness S) (cm : Committed Digest) (bl : Blinds E) (rep : Nat)
    (b : Batched E E S) (k : HiddenCoins E) (fit : k.opening.FitAt (hiddenSchedule S.m) S) :
    (hiddenOpening ω node leaf low saltBits pack unpack S w cm bl rep b k).2.Shaped S.m := by
  obtain ⟨⟨point, batch, folds, rounds, query⟩, pair⟩ := k
  obtain ⟨-, ff, each, fr, -⟩ := fit
  simp only at ff each fr
  rw [length_hiddenSchedule] at ff
  have R3 := levelsAt_ge S.m
  have lanesLast : lanesAt S.m (levelsAt S.m - 1) = 4 := by
    simp only [lanesAt, levelAt]; split <;> omega
  match folds, ff, each with
  | [], ff, _ => exact absurd ff (by simp; omega)
  | f₀ :: fs, ff, each =>
  obtain ⟨g₁, -⟩ := each 0 (by simp)
  simp only [List.get_eq_getElem, List.getElem_cons_zero] at g₁
  rw [hiddenSchedule_zero] at g₁
  rw [hiddenOpening_eq]
  simp only [hiddenRounds_eq, levelsFrom_eq, OpeningCoins.lanes0, List.headD_cons, List.modifyHead_cons]
  obtain ⟨fds, e, len, shape⟩ := levelStep_shape ω node leaf low saltBits unpack (hiddenSchedule S.m) w.tape
    ((List.range ((hiddenSchedule S.m).length - 1)).zip ({ f₀ with rounds := [] } :: fs)) _ _ [] [] (fun j h => by
      simp only [List.length_zip, List.length_range, List.length_cons] at h
      rw [List.getElem_zip, List.getElem_range]
      cases j with
      | zero => simpa using (each 0 (by simp)).2.1
      | succ j => simpa using (each (j + 1) (by simp; omega)).2.1)
  rw [List.nil_append] at e
  unfold HiddenResponse.Shaped
  rw [e]
  have zl : ((List.range ((hiddenSchedule S.m).length - 1)).zip ({ f₀ with rounds := [] } :: fs)).length =
      levelsAt S.m - 1 := by
    simp only [List.length_zip, List.length_range, List.length_cons, length_hiddenSchedule]; simp at ff; omega
  refine ⟨by simp [Front.length_rounds, g₁, lanesAt], by rw [len, zl], fun l h => ?_, ?_⟩
  · have h' : l < ((List.range ((hiddenSchedule S.m).length - 1)).zip ({ f₀ with rounds := [] } :: fs)).length := by
      rw [← len]; exact h
    obtain ⟨r, two⟩ := shape l h h'
    refine ⟨fun pos => ?_, two⟩
    rw [r, List.getElem_zip]
    obtain ⟨j, rfl⟩ : ∃ j, l = j + 1 := ⟨l - 1, by omega⟩
    have := (each (j + 1) (by rw [zl] at h'; simp at ff ⊢; omega)).1
    simp only [List.get_eq_getElem, List.getElem_cons_succ] at this
    rw [hiddenSchedule_succ S.m j (by rw [zl] at h'; omega)] at this
    simp [this, lanesAt]
  · simp [Front.length_rounds, fr, lanesLast, lastLevel]

omit [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] [DecidableEq E] [Inhabited Digest] in
theorem HiddenResponse.shaped_over {A B : Type} {S : Constraints} (f : Slot S → A → B) (g : A → B)
    (o : HiddenResponse Digest E A) : (o.over f g).Shaped S.m ↔ o.Shaped S.m := by
  simp [HiddenResponse.Shaped, HiddenResponse.over]

end shape

end Constructions.FlockTyped
