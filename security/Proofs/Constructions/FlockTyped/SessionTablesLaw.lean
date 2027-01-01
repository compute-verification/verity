module

public import constructions.FlockTyped.MaskedConversation
public import Proofs.Constructions.FlockTyped.RingSwitchTablesLaw

/-! **The checks from the tables are the checks**, where the folded row given is `foldedRow` and the packing's facts hold:
the plain session's (`equations_tables`) and the masked repetition's (`checkMaskedRepetition_tables`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Common

variable {F : Type} [Field F] [CharP F 2] [Extension F] {Digest : Type} [DecidableEq Digest]
  (lagrange : F → Fin 64 → F) (skip : SkipDomain F) (pinned : Fin 7 → F) (packing : Packing F) (facts : PackingFacts packing)
  (ω : ℕ → F) (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest) (saltBits : ℕ) (low : F → ℕ)
  (S : Constraints) (fold : RowFold F S) (is : fold = foldedRow lagrange S)

include facts in
omit [DecidableEq Digest] in
/-- The basis's sums are those of the front's basis. -/
theorem checkFront_sums {A : Type} [Sent F A] (links : Fin (2 * S.regions.length) → Claim F A S)
    (z : ZerocheckResponse A S) (l : LincheckResponse A S) (r : RingSwitchResponse F S) (c : RepetitionCoins F S) :
    (checkFront lagrange skip pinned packing S links z l r c (foldedRow lagrange S) (basisSums packing S)).1.basis =
      (checkFront lagrange skip pinned packing S links z l r c).1.sums :=
  switchedBasis_eq packing facts S _ c.ringSwitch _ _

include facts is in
theorem checkRepetition_tables {A : Type} [Sent F A] (cap : List Digest) (links : Fin (2 * S.regions.length) → Claim F A S)
    (m : RepetitionResponse Digest F A S) (c : RepetitionCoins F S) (o : Openings Digest) :
    checkRepetition lagrange skip pinned packing ω node leaf saltBits low S cap links m c o (tableParts packing S fold) =
      checkRepetition lagrange skip pinned packing ω node leaf saltBits low S cap links m c o := by
  subst is
  let f := front lagrange skip pinned packing S links m c
  exact congrArg (fun sums =>
    let v := checkOpeningOn ω packing.pack low node leaf saltBits S cap f.1.total sums m.opening c.opening o
    (f.2.1 ++ v.1, f.2.2, v.2)) (checkFront_sums lagrange skip pinned packing facts S links m.zerocheck m.lincheck m.ringSwitch c)

include facts is in
theorem equations_tables {A : Type} [Sent F A] (m : SessionResponse Digest F A S) (c : SessionCoins F S) :
    equations lagrange skip pinned packing ω node leaf saltBits low S m c (tableParts packing S fold) =
      equations lagrange skip pinned packing ω node leaf saltBits low S m c := by
  simp only [equations, checkRepetition_tables lagrange skip pinned packing facts ω node leaf saltBits low S fold is]

variable [DecidableEq F]

include facts is in
theorem checkMaskedRepetition_tables [Inhabited Digest] (padding : F) (tauLeaf : Word → List Bool → Digest) (point : ℕ → F)
    (rep : ℕ) (cap : List Digest) (links : Fin (2 * S.regions.length) → Claim F F S) (m : MaskedResponse Digest F S)
    (c : MaskedCoins F S) (o : MaskedOpenings Digest F) :
    checkMaskedRepetition lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S rep cap links m c o
        (tableParts packing S fold) Wide.tabulate =
      checkMaskedRepetition lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S rep cap links m c
        o := by
  subst is
  rw [show (Wide.tabulate : Wide (Affine F (padCount S)) → _) = id from funext Wide.tabulate_eq]
  let f := maskedFront lagrange skip pinned packing S links m.covered m.inner.c c.plain
  let r := (read m.covered).opening
  exact congrArg (fun sums =>
    let h := checkHiddenOn ω packing.pack low padding node leaf saltBits S rep cap (laneClaim f.1.total r c.opening.opening)
      sums r c.opening o.table
    let inner :=
      checkInner node leaf tauLeaf saltBits packing.bit point low m.pads (f.2.2 ++ h.1) m.inner c.inner o.inner
    (f.2.1 ++ h.2.1 ++ inner.1, h.2.2 && inner.2)) (checkFront_sums lagrange skip pinned packing facts S (fun i => (links i).lift)
      (read m.covered).zerocheck (read m.covered).lincheck (read m.covered).ringSwitch c.plain)

variable {Op : Nat → Type} {Blind : Type} {width : Nat} (D : CircuitDescription Op)
  (commit : Commitment Blind width) (constraints : DecidedStatement D commit → Constraints)
  [Inhabited Digest] (padding : F) (tauLeaf : Word → List Bool → Digest) (point : ℕ → F)
  (s : DecidedStatement D commit) {check : CheckPath Digest}

include facts in
/-- Both masked repetitions may use the table sums and any path verifier
agreeing at the advertised cap size. No validity hypothesis on the messages. -/
theorem maskedFlock_tables (h : CheckPath.Agrees node leaf saltBits check) (m c) :
    maskedFlock D commit constraints lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low
      s m c check (tableParts packing (constraints s) (foldedRow lagrange (constraints s))) =
    maskedFlock D commit constraints lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low s m c := by
  simp only [maskedFlock, maskedChecks, checkMaskedRepetition_eq lagrange skip pinned packing ω padding node leaf tauLeaf
    saltBits point low (constraints s) _ _ _ _ _ _ _ _ h,
    checkMaskedRepetition_tables lagrange skip pinned packing facts ω node leaf saltBits low (constraints s)
      _ rfl padding tauLeaf point]
  simp only [Wide.tabulate_id]

include facts in
/-- Even a malformed transcript receives the same decision. -/
theorem decideMaskedSession_tables (h : CheckPath.Agrees node leaf saltBits check)
    (coin : Codec F) (bits : Nat) (digest : Codec Digest) (size : Nat) :
    decideMaskedSession coin bits digest size D commit constraints lagrange skip pinned packing ω padding node leaf
      tauLeaf saltBits point low s check (tableParts packing (constraints s) (foldedRow lagrange (constraints s))) =
    decideMaskedSession coin bits digest size D commit constraints lagrange skip pinned packing ω padding node leaf
      tauLeaf saltBits point low s := by
  simp only [decideMaskedSession, maskedFlock_tables lagrange skip pinned packing facts ω node leaf saltBits low
    D commit constraints padding tauLeaf point s h]

end Constructions.FlockTyped
