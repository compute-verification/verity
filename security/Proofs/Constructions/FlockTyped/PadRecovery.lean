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

private theorem recovery_cover (sent : Session → Reply)
    (pool : ColumnPrefix F128 S → List Session) (seals : SealPrefix F128 S → List (F128 × List Bool))
    (c : Session) (valid : sealHash tauLeaf (sealValue second sent c) = sealDigest second sent c)
    (failed : ¬ PadsRecovered node leaf tauLeaf saltBits second sent (fun p k => pool (p, k))
      (fun p k r w ε γ => seals ((p, k), r, w, ε, γ)) c) :
    let p := columnPrefix second c
    let zs := seals (sealPrefix second c)
    (columnMissing node leaf saltBits second sent p c (pool p) ∨
     columnClash node leaf saltBits second sent p c (pool p)) ∨
    (sealMissing tauLeaf second sent c zs ∨ sealClash tauLeaf second sent c zs) := by
  intro p zs
  by_contra no
  simp only [not_or] at no
  obtain ⟨⟨present, columns⟩, seen, clean⟩ := no
  have opened : savedOpening (sealHash tauLeaf) (sealDigest second sent c) some zs ≠ none :=
    fun eq => seen ⟨valid, eq⟩
  obtain ⟨⟨τ, salt⟩, ok⟩ := Option.ne_none_iff_exists'.mp opened
  apply failed
  refine ⟨τ, salt, ok, ?_, ?_, not_not.mp columns⟩
  · by_contra clash
    exact clean ⟨(τ, salt), ok, clash⟩
  · exact fun j hj fresh miss => present ⟨j, hj, fresh, miss⟩

/-- Choose the comparisons independently. A union bound suffices even if
the same session supplies both conflicting openings. -/
theorem pad_recovery (coin : Codec F128) (bits : ℕ) (digest : Codec Digest) (width : ℕ)
    (σ : Strategy) (d : Reply) (shape : (maskedSessionPhase coin bits digest width S).Shaped d)
    (elements : List F128) (many : everyMaskedSession elements S ≠ [])
    (u v : ℕ) (hu : 0 < u) (hv : 0 < v) :
    let cs := everyMaskedSession elements S
    let sent := (maskedSessionPhase coin bits digest width S).sent d σ
    ∃ pool seals, (hits cs (fun c =>
      sealHash tauLeaf (sealValue second sent c) = sealDigest second sent c ∧
      ¬ PadsRecovered node leaf tauLeaf saltBits second sent pool seals c) : ℝ) ≤
      (columnRate node leaf saltBits second sent elements u + sealRate tauLeaf second sent elements v) *
        cs.length := by
  intro cs sent
  obtain ⟨pool, cols⟩ := column_rate node leaf saltBits second sent elements many u hu
  obtain ⟨seals, values⟩ := seal_rate tauLeaf second coin bits digest width σ d shape elements many v hv
  refine ⟨fun p k => pool (p, k), fun p k r w ε γ => seals ((p, k), r, w, ε, γ), ?_⟩
  rw [add_mul]
  refine le_trans ?_ (add_le_add cols values)
  rw [← Nat.cast_add]
  exact Nat.cast_le.mpr (hits.split cs fun c h =>
    recovery_cover node leaf tauLeaf saltBits second sent pool seals c h.1 h.2)

end Constructions.FlockTyped.Deployed
