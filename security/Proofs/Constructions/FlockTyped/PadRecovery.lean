module

public import Proofs.Constructions.FlockTyped.PadSeals
import security.Proofs.Finite

/-! Simultaneous recovery at the two commitment times of a masked repetition. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Rounds Rounds.Execution Common
open _root_.Flock (F128)

variable {Digest : Type} [DecidableEq Digest] {S : Constraints}
  (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest)
  (tauLeaf : Word → List Bool → Digest) (saltBits : ℕ) (second : Bool)

local notation "Session" => MaskedSessionCoins F128 S
local notation "Reply" => MaskedSessionResponse Digest F128 S

variable (read : MaskedSessionCoins F128 S → Option (MaskedSessionResponse Digest F128 S))

private theorem recovery_cover (sent : Session → Reply)
    (pool : ColumnPrefix F128 S → List Session) (seals : SealPrefix F128 S → List (Option (F128 × List Bool)))
    (c : Session) (parsed : read c = some (sent c))
    (fixed : (if second then (sent c).second else (sent c).first).pads =
      columnRoot second sent (columnPrefix second c))
    (valid : sealHash tauLeaf (sealValue second (sent c)) = sealDigest second (sent c))
    (failed : ¬ PadsRecovered node leaf tauLeaf saltBits second sent read (fun p k => pool (p, k))
      (fun p k r w ε γ => seals ((p, k), r, w, ε, γ)) c) :
    let p := columnPrefix second c
    let zs := seals (sealPrefix second c)
    (columnMissing node leaf saltBits second sent read p c (pool p) ∨
     columnClash node leaf saltBits second read c (pool p)) ∨
    (sealMissing tauLeaf second read c zs ∨ sealClash tauLeaf second read c zs) := by
  intro p zs
  by_contra no
  simp only [not_or] at no
  obtain ⟨⟨present, columns⟩, seen, clean⟩ := no
  have opened : savedOpening (sealHash tauLeaf) (sealDigest second (sent c)) id zs ≠ none :=
    fun eq => seen ⟨_, parsed, valid, eq⟩
  obtain ⟨⟨τ, salt⟩, ok⟩ := Option.ne_none_iff_exists'.mp opened
  apply failed
  refine ⟨τ, salt, ok, ?_, ?_, ?_⟩
  · by_contra clash
    exact clean ⟨_, parsed, (τ, salt), ok, clash⟩
  · exact fun j hj fresh miss => present ⟨j, hj, fresh, miss⟩
  · by_contra clash
    apply columns
    refine ⟨_, parsed, ?_⟩
    dsimp only
    rw [fixed]
    exact clash

/-- Choose the comparisons independently. A union bound suffices even if
the same session supplies both conflicting openings. -/
theorem pad_recovery (coin : Codec F128) (bits : ℕ) (digest : Codec Digest) (width : ℕ)
    (σ : Strategy) (d : Reply) (shape : (maskedSessionPhase coin bits digest width S).Shaped d)
    (agrees : ∀ (c : Session) m, c.Fit → read c = some m →
      (maskedSessionPhase coin bits digest width S).sent d σ c = m)
    (elements : List F128) (many : everyMaskedSession elements S ≠ [])
    (u v : ℕ) (hu : 0 < u) (hv : 0 < v) :
    let cs := everyMaskedSession elements S
    let sent := (maskedSessionPhase coin bits digest width S).sent d σ
    ∃ pool seals, (hits cs (fun c =>
      c.Fit ∧ read c = some (sent c) ∧
      sealHash tauLeaf (sealValue second (sent c)) = sealDigest second (sent c) ∧
      ¬ PadsRecovered node leaf tauLeaf saltBits second sent read pool seals c) : ℝ) ≤
      (columnRate node leaf saltBits second read elements u + sealRate tauLeaf second read elements v) *
        cs.length := by
  intro cs sent
  obtain ⟨pool, cols⟩ := column_rate node leaf saltBits second sent read elements many u hu
  obtain ⟨seals, values⟩ := seal_rate tauLeaf second read elements many
    (seal_fixed second read coin bits digest width σ d shape agrees elements) v hv
  refine ⟨fun p k => pool (p, k), fun p k r w ε γ => seals ((p, k), r, w, ε, γ), ?_⟩
  rw [add_mul]
  refine le_trans ?_ (add_le_add cols values)
  rw [← Nat.cast_add]
  refine Nat.cast_le.mpr (hits.split cs ?_)
  rintro c ⟨fit,parsed,valid,failed⟩
  refine recovery_cover node leaf tauLeaf saltBits second read sent pool seals c parsed ?_ valid failed
  cases second
  · exact (masked_sent_order coin bits digest width σ d c ⟨c.points,c.second,c.second⟩
      fit ⟨fit.2,fit.2⟩ rfl).2.1.1
  · exact ((masked_sent_order coin bits digest width σ d c ⟨c.points,c.first,c.first⟩
      fit ⟨fit.1,fit.1⟩ rfl).2.2 rfl).1

end Constructions.FlockTyped.Deployed
