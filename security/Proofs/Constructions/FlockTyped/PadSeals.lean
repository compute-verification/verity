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
  (read : MaskedSessionCoins F128 S → Option (MaskedSessionResponse Digest F128 S))

def sealDigest (m : MaskedSessionResponse Digest F128 S) :=
  (if second then m.second else m.first).inner.sealed

def sealValue (m : MaskedSessionResponse Digest F128 S) :=
  let o := if second then m.openings.2 else m.openings.1
  (o.inner.τ, o.inner.salt)

def sealHash (a : F128 × List Bool) := tauLeaf (packing.bit a.1) a.2

variable [DecidableEq Digest]

def sealMissing (c : MaskedSessionCoins F128 S) (runs : List (Option (F128 × List Bool))) : Prop :=
  ∃ m, read c = some m ∧
  let digest := sealDigest second m
  sealHash tauLeaf (sealValue second m) = digest ∧
    savedOpening (sealHash tauLeaf) digest id runs = none

def sealClash (c : MaskedSessionCoins F128 S) (runs : List (Option (F128 × List Bool))) : Prop :=
  ∃ m, read c = some m ∧
  let digest := sealDigest second m
  let o := sealValue second m
  ∃ a, savedOpening (sealHash tauLeaf) digest id runs = some a ∧
    HashCollision.between (fun z : Word × List Bool => tauLeaf z.1 z.2)
      (packing.bit o.1, o.2) (packing.bit a.1, a.2) ≠ none

def sealAnswers (p : SealPrefix F128 S) (ys : List (F128 × (Fin innerQueries → F128))) :=
  ys.map fun y => (read (sealJoin second p y)).map (sealValue second)

noncomputable def sealCollisionRate (elements : List F128) (n : ℕ) :=
  let cs := everyMaskedSession elements S
  let trials := Transfer.pairs cs (seqs (sealSuffixes elements) n)
  (hits trials (fun t => sealClash tauLeaf second read t.1
      (sealAnswers second read (sealPrefix second t.1) t.2)) : ℝ) / trials.length

noncomputable def sealRate (elements : List F128) (n : ℕ) :=
  1 / (Real.exp 1 * n) +
    sealCollisionRate tauLeaf second read elements n

variable (coin : Codec F128) (bits : ℕ) (digest : Codec Digest) (width : ℕ)
  (σ : Strategy) (d : MaskedSessionResponse Digest F128 S)
  (shape : (maskedSessionPhase coin bits digest width S).Shaped d)

include shape in
omit [DecidableEq Digest] in
theorem seal_fixed (agrees : ∀ (c : MaskedSessionCoins F128 S) m, c.Fit → read c = some m →
    (maskedSessionPhase coin bits digest width S).sent d σ c = m)
    (elements : List F128) (p : SealPrefix F128 S) (hp : p ∈ sealPrefixes elements S) :
    ∃ root, ∀ y m, read (sealJoin second p y) = some m → sealDigest second m = root := by
  rcases p with ⟨⟨points, other⟩, plain, pair, ε, γ⟩
  obtain ⟨h, k⟩ := mem_pairs.mp hp
  have fit := fit_maskedDraws (mem_pairs.mp h).2
  have sizes := fit_repetitionDraws (mem_pairs.mp k).1
  obtain ⟨_, _, _, _, f, _, order⟩ :=
    masked_inner_choices coin bits digest width σ d shape points second other fit plain pair sizes
  refine ⟨f ε γ, ?_⟩
  rintro ⟨β, q⟩ m parsed
  have current : (⟨plain, pair, ε, List.ofFn γ, β, List.ofFn q⟩ : MaskedCoins F128 S).Fit :=
    ⟨sizes, List.length_ofFn, List.length_ofFn⟩
  rw [← agrees _ m (by cases second; exact ⟨current,fit⟩; exact ⟨fit,current⟩) parsed]
  have eq := congrArg (fun r => r.inner.sealed) (order ε γ β q)
  cases second <;> simpa only [sealDigest, sealJoin, innerSession, Bool.false_eq_true, ↓reduceIte] using eq

/-- Only successful replies at a common prefix need to agree on the digest. -/
theorem seal_rate (elements : List F128) (many : everyMaskedSession elements S ≠ [])
    (stable : ∀ p ∈ sealPrefixes elements S, ∃ root, ∀ y m,
      read (sealJoin second p y) = some m → sealDigest second m = root)
    (n : ℕ) (pos : 0 < n) :
    let cs := everyMaskedSession elements S
    ∃ seals : SealPrefix F128 S → List (Option (F128 × List Bool)),
      (hits cs (fun c => let p := sealPrefix second c
        sealMissing tauLeaf second read c (seals p) ∨ sealClash tauLeaf second read c (seals p)) : ℝ) ≤
        sealRate tauLeaf second read elements n * cs.length := by
  intro cs
  let answers := sealAnswers second read
  obtain ⟨pick, _, bound⟩ := missing_or_collision cs many _ _ _ (sealPrefix second)
    (seal_split elements S second) (fun p _ => seal_back second p) n (1 / (Real.exp 1 * n))
    (fun p c ys => sealMissing tauLeaf second read c (answers p ys))
    (fun p c ys => sealClash tauLeaf second read c (answers p ys)) (by
      intro p hp trials
      obtain ⟨root, fixed⟩ := stable p hp
      let value := fun y => (read (sealJoin second p y)).map (sealValue second)
      have lost := hits_unopened (sealHash tauLeaf) root value
        (sealSuffixes elements) n pos
      rw [one_div, mul_comm _ (trials.length : ℝ), ← div_eq_mul_inv]
      apply (le_div_iff₀ (by positivity)).mpr
      refine le_trans (mul_le_mul_of_nonneg_right (Nat.cast_le.mpr (hits.mono trials ?_))
        (by positivity)) lost
      rintro ⟨y, zs⟩ ⟨m, parsed, ok, miss⟩
      have eq := fixed y m parsed
      refine ⟨⟨sealValue second m, congrArg (Option.map (sealValue second)) parsed, ok.trans eq⟩, ?_⟩
      simpa only [answers, sealAnswers, eq, value, savedOpening, id_eq,
        List.findSome?_map, Function.comp_def] using miss)
  exact ⟨fun p => answers p (pick p), bound⟩

end Constructions.FlockTyped.Deployed
