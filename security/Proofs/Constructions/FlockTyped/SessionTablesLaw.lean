import constructions.FlockTyped.MaskedTables
import Proofs.Constructions.FlockTyped.OpeningTablesLaw

/-! **The checks from the tables are the checks**, where the folded row given is `foldedRow`: the plain session's
(`equationsTables_eq`) and the masked repetition's (`checkMaskedRepetitionTables_eq`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity

variable {F : Type} [Field F] [CharP F 2] [Extension F] {Digest : Type} [DecidableEq Digest]
  (lagrange : F → Fin 64 → F) (skip : SkipDomain F) (pinned : Fin 7 → F) (packing : Packing F) (ω : ℕ → F)
  (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest) (saltBits : ℕ) (low : F → ℕ)

theorem equationsTables_eq {A : Type} [Sent F A] (S : Constraints) (row : RowFold F S) (is : row = foldedRow lagrange S)
    (m : SessionResponse Digest F A S) (c : SessionCoins F S) :
    equationsTables lagrange skip pinned packing ω node leaf saltBits low S row m c =
      equations lagrange skip pinned packing ω node leaf saltBits low S m c := by
  subst is
  have opening : ∀ cap b r k, checkOpeningTables ω packing.pack low node leaf saltBits S cap (b : Batched F A S) r k =
      checkOpening ω packing.pack low node leaf saltBits S cap b r k :=
    fun cap b r k => funext fun o => checkOpeningTables_eq ω packing.pack low node leaf saltBits S cap b r k o
  simp only [equationsTables, equations, checkRepetitionTables, checkRepetition, front, checkLincheckTables_eq, opening]

variable [DecidableEq F]

theorem checkHiddenTables_eq {k : ℕ} (pack : Word → F) (c : F) (S : Constraints) (rep : ℕ) (cap : List Digest)
    (b : Batched F (Affine F k) S) (r : HiddenResponse Digest F (Affine F k)) (coins : HiddenCoins F) (o : Openings Digest) :
    checkHiddenTables ω pack low c node leaf saltBits S rep cap b r coins o =
      checkHidden ω pack low c node leaf saltBits S rep cap b r coins o := by
  simp only [checkHiddenTables, checkHidden, blindSumTables_eq, laneClaimTables_eq, checkFromTables_eq]

theorem checkMaskedRepetitionTables_eq [Inhabited Digest] (padding : F) (tauLeaf : Word → List Bool → Digest) (point : ℕ → F)
    (S : Constraints) (row : RowFold F S) (is : row = foldedRow lagrange S) (rep : ℕ) (cap : List Digest)
    (links : Fin (2 * S.regions.length) → Claim F F S) (m : MaskedResponse Digest F S) (c : MaskedCoins F S)
    (o : MaskedOpenings Digest F) :
    checkMaskedRepetitionTables lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S row rep cap links m c o =
      checkMaskedRepetition lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S rep cap links m c o := by
  subst is
  have front : maskedFrontTables (Digest := Digest) lagrange skip pinned packing S (foldedRow lagrange S) =
      maskedFront lagrange skip pinned packing S := rfl
  simp only [checkMaskedRepetitionTables, checkMaskedRepetition, checkHiddenTables_eq, front]

end Constructions.FlockTyped
