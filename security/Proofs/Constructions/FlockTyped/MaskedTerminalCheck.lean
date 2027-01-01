module

public import Proofs.Constructions.FlockTyped.MaskedRepetitionSound
public import Proofs.Constructions.FlockTyped.OpeningTerminalPool

/-! The last opening equation of an arbitrary masked repetition. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity

variable {F Digest : Type} [Field F] [Extension F] [DecidableEq F]
  [Inhabited Digest] [DecidableEq Digest] {S : Constraints}
  (lagrange : F → Fin 64 → F) (skip : SkipDomain F) (pinned : Fin 7 → F)
  (packing : Packing F) (ω : ℕ → F) (padding : F)
  (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest)
  (tauLeaf : Word → List Bool → Digest) (saltBits : ℕ) (point : ℕ → F) (low : F → ℕ)

/-- The clear checks after the hand-over read the basis alone.
The initial total is used only by the hand-over equations. -/
def openingBasis (links : Fin (2 * S.regions.length) → Claim F F S)
    (m : MaskedMessages Digest F F S) (c : RepetitionCoins F S) : Batched F F S :=
  ⟨0, (maskedFront lagrange skip pinned packing S links m 0 c).1.basis⟩

omit [Extension F] [DecidableEq F] [Inhabited Digest] [DecidableEq Digest] in
theorem openingBasis_congr (links : Fin (2 * S.regions.length) → Claim F F S)
    (m n : MaskedMessages Digest F F S) (c d : RepetitionCoins F S)
    (sent : (m.zerocheck, m.lincheck, m.ringSwitch) = (n.zerocheck, n.lincheck, n.ringSwitch))
    (front : (c.zerocheck, c.lincheck, c.ringSwitch) = (d.zerocheck, d.lincheck, d.ringSwitch)) :
    openingBasis lagrange skip pinned packing links m c = openingBasis lagrange skip pinned packing links n d := by
  simp only [Prod.mk.injEq] at sent front
  simp only [openingBasis, maskedFront, checkFront, read, MaskedMessages.over,
    sent.1, sent.2.1, sent.2.2, front.1, front.2.1, front.2.2]

/-- The actual verifier already checks the clear suffix on the transmitted
messages. This part of soundness needs no extracted pads. -/
theorem masked_terminal_check (rep : ℕ) (cap : List Digest)
    (links : Fin (2 * S.regions.length) → Claim F F S) (m : MaskedResponse Digest F S)
    (c : MaskedCoins F S) (o : MaskedOpenings Digest F) :
    let test := checkMaskedRepetition lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low
      S rep cap links m c o
    let b := openingBasis lagrange skip pinned packing links m.covered c.plain
    let checked := checkHidden ω packing.pack low padding node leaf saltBits S rep cap b
      m.covered.opening c.opening o.table
    Hold test.1 → test.2 = true → Hold checked.2.1 ∧ checked.2.2 = true := by
  intro test b checked eqs ok
  refine ⟨fun e he => eqs e (List.mem_append_left _ (List.mem_append_right _ he)), ?_⟩
  have h := (Bool.and_eq_true_iff.mp ok).1
  simpa only [test, checked, b, openingBasis, checkMaskedRepetition, checkMaskedWith, checkHidden, checkHiddenOn, checkHiddenWith,
    read, MaskedMessages.over, HiddenResponse.over, List.length_mapIdx] using! h

end Constructions.FlockTyped
