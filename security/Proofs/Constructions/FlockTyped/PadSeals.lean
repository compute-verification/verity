module

public import Proofs.Constructions.FlockTyped.PadColumns

/-! Recover the value sealed before the evaluation challenge. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Rounds Rounds.Execution Common
open _root_.Flock (F128)

variable {Digest : Type} {S : Constraints}
  (tauLeaf : Word → List Bool → Digest) (second : Bool)
  (sent : MaskedSessionCoins F128 S → MaskedSessionResponse Digest F128 S)

def sealDigest (c : MaskedSessionCoins F128 S) :=
  (if second then (sent c).second else (sent c).first).inner.sealed

def sealValue (c : MaskedSessionCoins F128 S) :=
  let o := if second then (sent c).openings.2 else (sent c).openings.1
  (o.inner.τ, o.inner.salt)

def sealHash (a : F128 × List Bool) := tauLeaf (packing.bit a.1) a.2

variable [DecidableEq Digest]

def sealMissing (c : MaskedSessionCoins F128 S) (runs : List (F128 × List Bool)) : Prop :=
  let digest := sealDigest second sent c
  sealHash tauLeaf (sealValue second sent c) = digest ∧
    savedOpening (sealHash tauLeaf) digest some runs = none

def sealClash (c : MaskedSessionCoins F128 S) (runs : List (F128 × List Bool)) : Prop :=
  let digest := sealDigest second sent c
  let o := sealValue second sent c
  ∃ a, savedOpening (sealHash tauLeaf) digest some runs = some a ∧
    HashCollision.between (fun z : Word × List Bool => tauLeaf z.1 z.2)
      (packing.bit o.1, o.2) (packing.bit a.1, a.2) ≠ none

def sealAnswers (p : SealPrefix F128 S) (ys : List (F128 × (Fin innerQueries → F128))) :=
  ys.map fun y => sealValue second sent (sealJoin second p y)

noncomputable def sealCollisionRate (elements : List F128) (n : ℕ) :=
  let cs := everyMaskedSession elements S
  let trials := Transfer.pairs cs (seqs (sealSuffixes elements) n)
  (hits trials (fun t => sealClash tauLeaf second sent t.1
      (sealAnswers second sent (sealPrefix second t.1) t.2)) : ℝ) / trials.length

noncomputable def sealRate (elements : List F128) (n : ℕ) :=
  1 / (Real.exp 1 * n) +
    sealCollisionRate tauLeaf second sent elements n

variable (coin : Codec F128) (bits : ℕ) (digest : Codec Digest) (width : ℕ)
  (σ : Strategy) (d : MaskedSessionResponse Digest F128 S)
  (shape : (maskedSessionPhase coin bits digest width S).Shaped d)

include shape in
omit [DecidableEq Digest] in
theorem seal_fixed (elements : List F128) (p : SealPrefix F128 S) (hp : p ∈ sealPrefixes elements S) :
    let run := (maskedSessionPhase coin bits digest width S).sent d σ
    ∃ root, ∀ y, sealDigest second run (sealJoin second p y) = root := by
  intro run
  rcases p with ⟨⟨points, other⟩, plain, pair, ε, γ⟩
  obtain ⟨h, k⟩ := mem_pairs.mp hp
  have fit := fit_maskedDraws (mem_pairs.mp h).2
  have sizes := fit_repetitionDraws (mem_pairs.mp k).1
  obtain ⟨_, _, _, _, f, _, order⟩ :=
    masked_inner_choices coin bits digest width σ d shape points second other fit plain pair sizes
  refine ⟨f ε γ, ?_⟩
  rintro ⟨β, q⟩
  have eq := congrArg (fun r => r.inner.sealed) (order ε γ β q)
  cases second <;> simpa only [sealDigest, sealJoin, innerSession, run, Bool.false_eq_true, ↓reduceIte] using eq

include shape in
theorem seal_rate (elements : List F128) (many : everyMaskedSession elements S ≠ [])
    (n : ℕ) (pos : 0 < n) :
    let cs := everyMaskedSession elements S
    let run := (maskedSessionPhase coin bits digest width S).sent d σ
    ∃ seals : SealPrefix F128 S → List (F128 × List Bool),
      (hits cs (fun c => let p := sealPrefix second c
        sealMissing tauLeaf second run c (seals p) ∨ sealClash tauLeaf second run c (seals p)) : ℝ) ≤
        sealRate tauLeaf second run elements n * cs.length := by
  intro cs run
  let answers := sealAnswers second run
  obtain ⟨pick, _, bound⟩ := missing_or_collision cs many _ _ _ (sealPrefix second)
    (seal_split elements S second) (fun p _ => seal_back second p) n (1 / (Real.exp 1 * n))
    (fun p c ys => sealMissing tauLeaf second run c (answers p ys))
    (fun p c ys => sealClash tauLeaf second run c (answers p ys)) (by
      intro p hp trials
      obtain ⟨root, fixed⟩ := seal_fixed second coin bits digest width σ d shape elements p hp
      let value := fun y => sealValue second run (sealJoin second p y)
      have lost := hits_unopened (sealHash tauLeaf) root (fun y => some (value y))
        (sealSuffixes elements) n pos
      rw [one_div, mul_comm _ (trials.length : ℝ), ← div_eq_mul_inv]
      apply (le_div_iff₀ (by positivity)).mpr
      refine le_trans (mul_le_mul_of_nonneg_right (Nat.cast_le.mpr (hits.mono trials ?_))
        (by positivity)) lost
      rintro ⟨y, zs⟩ ⟨ok, miss⟩
      refine ⟨⟨value y, rfl, ok.trans (fixed y)⟩, ?_⟩
      simpa only [answers, sealAnswers, run, fixed, value, savedOpening,
        List.findSome?_map, Function.comp_def] using miss)
  exact ⟨fun p => answers p (pick p), bound⟩

end Constructions.FlockTyped.Deployed
