module

public import Proofs.Constructions.FlockTyped.MaskedFrontSound
public import Proofs.Constructions.FlockTyped.MaskedRepetitionLaw
public import Proofs.Constructions.FlockTyped.InnerSound

/-! What remains after recovering the pads of one masked repetition. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity

variable {F : Type} [Field F] [Extension F] [CharP F 2] [DecidableEq F]
  {Digest : Type} [Inhabited Digest] [DecidableEq Digest] {S : Constraints}

/-- Once the inner argument establishes the rows at fixed pads, the actual
masked check implies the plain front and the hidden opening at the same
claim, with unchanged cap, challenges, and authentication paths. -/
theorem maskedRepetition_sound_of_rows (lagrange : F → Fin 64 → F) (skip : SkipDomain F) (pinned : Fin 7 → F)
    (packing : Packing F) (ω : ℕ → F) (padding : F) (node : Digest → Digest → Digest)
    (leaf : List Word → List Bool → Digest) (tauLeaf : Word → List Bool → Digest)
    (saltBits : ℕ) (point : ℕ → F) (low : F → ℕ) (rep : ℕ) (cap : List Digest)
    (links : Fin (2 * S.regions.length) → Claim F F S) (m : MaskedResponse Digest F S) (c : MaskedCoins F S)
    (o : MaskedOpenings Digest F) (h : Fin (padCount S) → F)
    (closed : h (Slot.product : Slot S).index = h (Slot.a : Slot S).index * h (Slot.b : Slot S).index) :
    let test := checkMaskedRepetition lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low
      S rep cap links m c o
    let fr := maskedFront lagrange skip pinned packing S links m.covered m.inner.c c.plain
    let v := checkHidden ω packing.pack low padding node leaf saltBits S rep cap fr.1 (read m.covered).opening
      c.opening o.table
    let u := cover h m.covered
    let f := checkFront lagrange skip pinned packing S (fun i => (links i).lift) u.zerocheck u.lincheck u.ringSwitch c.plain
    let opening := checkHidden ω packing.pack low padding node leaf saltBits S rep cap f.1 u.opening c.opening o.table
    Hold test.1 → test.2 = true → (∀ e ∈ fr.2.2 ++ v.1, e.1.eval h = e.2.eval h) →
      f.2.2.Holds ∧ Hold f.2.1 ∧ Hold opening.1 ∧ Hold opening.2.1 ∧ opening.2.2 = true := by
  intro test fr v u f opening eqs ok rows
  have clear : Hold (fr.2.1 ++ v.2.1) := fun e he => eqs e (List.mem_append_left _ he)
  obtain ⟨total, basis, product, checks⟩ := maskedFront_sound lagrange skip pinned packing links h m.covered
    m.inner.c c.plain closed (fun e he => clear e (List.mem_append_left _ he))
      (fun e he => rows e (List.mem_append_left _ he))
  have same := masked_checkHidden h ω packing.pack low padding node leaf saltBits S rep cap fr.1
    (read m.covered).opening c.opening o.table
  have claim : (⟨fr.1.total.eval h, fr.1.basis⟩ : Batched F F S) = f.1 := by
    rw [show fr.1.total.eval h = f.1.total from total, show fr.1.basis = f.1.basis from basis]
  have response : (read m.covered).opening.eval h = u.opening := by
    have eval := eval_read_cover h u
    rw [show cover h u = m.covered from cover_cover h m.covered] at eval
    rw [← HiddenResponse.over_eval]
    exact congrArg MaskedMessages.opening eval
  rw [claim, response] at same
  obtain ⟨hand, last⟩ := same
  change _ = opening.1 at hand
  change v.2 = opening.2 at last
  refine ⟨product, checks, ?_, ?_, ?_⟩
  · rw [← hand]
    intro e he
    obtain ⟨r, hr, rfl⟩ := List.mem_map.mp he
    exact rows r (List.mem_append_right _ hr)
  · rw [← last]
    exact fun e he => clear e (List.mem_append_right _ he)
  · rw [← last]
    exact (Bool.and_eq_true_iff.mp ok).1

end Constructions.FlockTyped
