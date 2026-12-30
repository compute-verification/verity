import Proofs.Constructions.FlockTyped.DeployedInner
import Proofs.Constructions.FlockTyped.DeployedSessionFrames

/-! **The inner check's rounds on a record that fits a coin array**: the bytes the deployed inner check frames depend on
the inner proof and the pending bytes alone (`innerBytes`), so every record that fits the coin array with them answers
the inner check (`inner_answered`), and its coins are the coin array's (`innerCoins_agree`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open FlockSoundness FlockSoundness.Refine
open _root_.Flock (F128 Round)
open _root_.Flock.RecAlgebra (Fits)

/-- The bytes the inner check frames before each of its four rounds, from round k with `pending` before the first, for n
    rows. -/
def innerBytes (pr : _root_.Flock.Zk.InnerProof) (finalC : F128) (n k : ℕ) (pending : ByteArray) (j : ℕ) : ByteArray :=
  if j = k then ⟨(pending.data.toList ++
    encs [.label _root_.Flock.Zk.LABEL_INNER.toUTF8, .one finalC, .sq 1 1]).toArray⟩
  else if j = k + 1 then ⟨(encs [.vec [pr.rho, pr.sigma], .sq 2 (n + 3)]).toArray⟩
  else if j = k + 2 then ⟨(encs [.bytes pr.tauCommit, .sq 1 1]).toArray⟩
  else ⟨(encs [.vec pr.y.toList, .sq 2 innerQueries]).toArray⟩

/-- The inner check's coin counts in a coin array, from round k: one, n + 3, one and the queries'. -/
structure InnerCounts (n : ℕ) (κ : Array (Array F128)) (k : ℕ) : Prop where
  sacrifice : (κ[k]!).size = 1
  batch : (κ[k + 1]!).size = n + 3
  β : (κ[k + 2]!).size = 1
  columns : (κ[k + 3]!).size = innerQueries

/-- **A record that fits a coin array with the framed bytes answers the inner check**, on the coin array's counts, from
    any pending bytes. -/
theorem innerBytes_answered (pr : _root_.Flock.Zk.InnerProof) (finalC : F128) (n : ℕ) (κ : Array (Array F128))
    (k k' : ℕ) (P : ByteArray) (rs : Array Round) (counts : InnerCounts n κ k) (far : k + 4 ≤ k')
    (fits : Fits κ (innerBytes pr finalC n k P) rs k k') : InnerAnswered pr finalC n ⟨rs, k, P⟩ := by
  obtain ⟨-, n₀, -, b₀⟩ := fits_round fits (j := k) le_rfl (by omega)
  obtain ⟨-, n₁, -, b₁⟩ := fits_round fits (j := k + 1) (by omega) (by omega)
  obtain ⟨-, n₂, -, b₂⟩ := fits_round fits (j := k + 2) (by omega) (by omega)
  obtain ⟨-, n₃, -, b₃⟩ := fits_round fits (j := k + 3) (by omega) (by omega)
  simp only [innerBytes, ↓reduceIte, Nat.add_eq_left, Nat.add_left_cancel_iff, OfNat.ofNat_ne_zero,
    Nat.reduceEqDiff, one_ne_zero] at b₀ b₁ b₂ b₃
  exact ⟨⟨n₀.trans counts.sacrifice, b₀⟩, ⟨n₁.trans counts.batch, answersL_of b₁⟩, ⟨n₂.trans counts.β, b₂⟩,
    ⟨n₃.trans counts.columns, answersL_of b₃⟩⟩

/-- **The inner check's converse's record**: some bytes, the same for every record, at which each record that fits the
    coin array answers the inner check. -/
theorem inner_answered (pr : _root_.Flock.Zk.InnerProof) (finalC : F128) (n : ℕ) (κ : Array (Array F128)) (k : ℕ)
    (counts : InnerCounts n κ k) : ∃ F : ℕ → ByteArray, ∀ rs, Fits κ F rs k (k + 4) → RoundsWF rs →
      InnerAnswered pr finalC n ⟨rs, k, ByteArray.empty⟩ :=
  ⟨_, fun rs fits _ => innerBytes_answered pr finalC n κ k _ _ rs counts le_rfl fits⟩

/-- The inner coins depend on their four rounds' coins alone. -/
theorem innerCoins_agree (rs rs' : Array Round) (k : ℕ)
    (h : ∀ j, k ≤ j → j < k + 4 → (rs[j]!).coins = (rs'[j]!).coins) : innerCoins rs k = innerCoins rs' k := by
  unfold innerCoins oneAt coinsAt
  rw [h k le_rfl (by omega), h (k + 1) (by omega) (by omega), h (k + 2) (by omega) (by omega),
    h (k + 3) (by omega) (by omega)]

end Constructions.FlockTyped.Deployed
