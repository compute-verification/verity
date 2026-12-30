import constructions.FlockTyped.MaskedTables
import Proofs.Constructions.FlockTyped.RingSwitchTablesLaw

/-! **The checks from the tables are the checks**, where the folded row given is `foldedRow` and the packing's facts hold:
the plain session's (`equationsTables_eq`) and the masked repetition's (`checkMaskedRepetitionTables_eq`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity

variable {F : Type} [Field F] [CharP F 2] [Extension F] {Digest : Type} [DecidableEq Digest]
  (lagrange : F → Fin 64 → F) (skip : SkipDomain F) (pinned : Fin 7 → F) (packing : Packing F) (facts : PackingFacts packing)
  (ω : ℕ → F) (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest) (saltBits : ℕ) (low : F → ℕ)

include facts in
omit [DecidableEq Digest] in
/-- The sums the ring switch hands the opening are its batched basis's. -/
theorem checkRingSwitchTables_sums {A : Type} [Sent F A] (S : Constraints) (cs : Fin S.claims → Claim F A S)
    (m : RingSwitchResponse F S) (c : RingSwitchCoins F S) :
    (checkRingSwitchTables packing S cs m c).2.1 = (checkRingSwitch packing S cs m c).1.sums :=
  switchedBasis_eq packing facts S _ c _ _

include facts in
theorem equationsTables_eq {A : Type} [Sent F A] (S : Constraints) (row : RowFold F S) (is : row = foldedRow lagrange S)
    (m : SessionResponse Digest F A S) (c : SessionCoins F S) :
    equationsTables lagrange skip pinned packing ω node leaf saltBits low S row m c =
      equations lagrange skip pinned packing ω node leaf saltBits low S m c := by
  subst is
  have opening : ∀ cap (cs : Fin S.claims → Claim F A S) s k r l o,
      checkOpeningOn ω packing.pack low node leaf saltBits S cap (checkRingSwitchTables packing S cs s k).1
        (checkRingSwitchTables packing S cs s k).2.1 r l o =
      checkOpening ω packing.pack low node leaf saltBits S cap (checkRingSwitch packing S cs s k).1 r l o :=
    fun cap cs s k r l o => by rw [checkRingSwitchTables_sums packing facts S cs s k]; rfl
  simp only [equationsTables, equations, checkRepetitionTables, checkRepetition, front, checkLincheckTables_eq, opening]
  rfl

variable [DecidableEq F]

include facts in
theorem checkMaskedRepetitionTables_eq [Inhabited Digest] (padding : F) (tauLeaf : Word → List Bool → Digest) (point : ℕ → F)
    (S : Constraints) (row : RowFold F S) (is : row = foldedRow lagrange S) (rep : ℕ) (cap : List Digest)
    (links : Fin (2 * S.regions.length) → Claim F F S) (m : MaskedResponse Digest F S) (c : MaskedCoins F S)
    (o : MaskedOpenings Digest F) :
    checkMaskedRepetitionTables lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S row rep cap links m c o =
      checkMaskedRepetition lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S rep cap links m c o := by
  subst is
  let front := maskedFront lagrange skip pinned packing S links m.covered m.inner.c c.plain
  let tables := maskedFrontTables lagrange skip pinned packing S (foldedRow lagrange S) links m.covered m.inner.c c.plain
  have sums : tables.1.2 = front.1.sums := checkRingSwitchTables_sums packing facts S _ _ _
  have hidden : checkHiddenOn ω packing.pack low padding node leaf saltBits S rep cap
      (laneClaimTables tables.1.1 (read m.covered).opening c.opening.opening) tables.1.2 (read m.covered).opening c.opening o.table =
      checkHidden ω packing.pack low padding node leaf saltBits S rep cap front.1 (read m.covered).opening c.opening o.table := by
    rw [laneClaimTables_eq, sums]; rfl
  -- both checks end in the inner check on the front's rows and the hand-over's
  let join := fun (h : List (Equation (Affine F (padCount S))) × List (Equation F) × Bool) =>
    let inner := checkInner node leaf tauLeaf packing.bit point low m.pads (front.2.2 ++ h.1) m.inner c.inner o.inner
    (front.2.1 ++ h.2.1 ++ inner.1, h.2.2 && inner.2)
  exact congrArg join hidden

end Constructions.FlockTyped
