import Proofs.Constructions.FlockTyped.Completeness
import Proofs.Constructions.FlockTyped.MaskedCompleteness
import Proofs.Constructions.FlockTyped.DeployedPacking
import Proofs.Constructions.FlockTyped.DeployedOpeningRounds

/-! Flock's and masked Flock's completeness at the deployed field F128, at every m they take: the honest session is
rejected on at most 2(m − 13) in 2^128 of the uniform draws (`completeness_at`), the honest masked session, or its stop,
on at most 2((m − 11)·2^128 + 1) in 2^256 (`masked_completeness_at`); both at most 2^-122 (`completeness_at_pow`,
`masked_completeness_at_pow`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Verity.Security
open _root_.Flock (F128)

noncomputable instance numbers : Fintype F128 := Fintype.ofEquiv _ read.toEquiv.symm

/-- Every number of F128, once each. -/
noncomputable def everyNumber : List F128 := (Finset.univ : Finset F128).toList

theorem length_everyNumber : everyNumber.length = 2 ^ 128 := by
  rw [everyNumber, Finset.length_toList, Finset.card_univ, Fintype.card_congr read.toEquiv, FlockLevel3.card_F]

theorem everyNumber_ne_nil : everyNumber ≠ [] := fun h => by simpa [h] using length_everyNumber

variable (ω : ℕ → F128) {Digest : Type} [Inhabited Digest] [DecidableEq Digest] (node : Digest → Digest → Digest)
  (leaf : List Word → List Bool → Digest) (saltBits : ℕ) (low : F128 → ℕ)
  {Op : ℕ → Type} {Blind : Type} {width : ℕ} (D : CircuitDescription Op) (eval : ∀ {n}, Op n → Bits n → Bool)
  (commit : Commitment Blind width) (constraints : DecidedStatement D commit → Constraints)
  (encode : (s : DecidedStatement D commit) → Opening D (Blind := Blind) → Table (constraints s))

/-- **Flock at the deployed field**: at every m from 22 to 35, the honest session is rejected on at most
    2(m − 13)·N/2^128 of the N uniform draws. -/
theorem completeness_at (correct : EncodeCorrect D eval commit constraints encode) (s : DecidedStatement D commit)
    (h1 : 22 ≤ (constraints s).m) (h2 : (constraints s).m ≤ 35) :
    Completeness D eval commit constraints encode lagrange skip pinned packing ω node leaf saltBits low s
      (uniformDraws everyNumber saltBits (constraints s))
      (2 * ((constraints s).m - 13) * (uniformDraws everyNumber saltBits (constraints s)).length / 2 ^ 128) := by
  have h := completeness lagrange skip pinned facts fixed packing packing_facts ω node leaf saltBits low D eval commit
    constraints encode everyNumber (Finset.nodup_toList _) everyNumber_ne_nil correct s h1 h2
  rwa [length_everyNumber] at h

/-- **Masked Flock at the deployed field**: at every m from 25 to 35, with any tapes whose salts hold `tapeBits` bits
    and whose pads' salts have `saltBits` bits, the honest masked session is rejected, or not sent, on at most
    2((m − 11)·2^128 + 1)·N/2^256 of the N uniform draws, and those where the mask slot's rank test fails. -/
theorem masked_completeness_at (padding : F128) (tauLeaf : Word → List Bool → Digest) (point : ℕ → F128)
    (slot : DecidedStatement D commit → MaskSlot) (correct : EncodeCorrect D eval commit constraints encode)
    (s : DecidedStatement D commit) (unread : (slot s).Unread (constraints s)) (h1 : 25 ≤ (constraints s).m)
    (h2 : (constraints s).m ≤ 35) (tapes : List (MaskedTape F128 (constraints s)))
    (long : ∀ t ∈ tapes, tapeBits saltBits (constraints s) ≤ t.salts.length)
    (padded : ∀ t ∈ tapes, ∀ r, (t.pads r).Salted saltBits) :
    MaskedCompleteness D eval commit constraints encode slot lagrange skip pinned packing ω padding node leaf tauLeaf
      saltBits point low s (maskedUniformDraws everyNumber tapes)
      (2 * (((constraints s).m - 13 + 2) * 2 ^ 128 + 1) * (maskedUniformDraws everyNumber tapes).length / (2 ^ 128) ^ 2 +
        hits (maskedUniformDraws everyNumber tapes) (RankFails packing pinned (slot s))) := by
  have h := masked_completeness lagrange skip pinned facts fixed packing packing_facts ω padding node leaf tauLeaf saltBits
    point low D eval commit constraints encode slot everyNumber (Finset.nodup_toList _) everyNumber_ne_nil correct s unread
    h1 h2 tapes long padded
  rwa [length_everyNumber] at h

/-- A share of at most a in a·b is one in b. -/
theorem share_le {k a b n : ℕ} (small : k ≤ a) (pos : 0 < a) : k * n / (a * b) ≤ n / b :=
  (Nat.div_le_div_right (Nat.mul_le_mul_right n small)).trans (Nat.mul_div_mul_left n b pos).le

/-- **Flock at the deployed field, as a power of two**: at every m from 22 to 35, at most 2^-122 of the draws. -/
theorem completeness_at_pow (correct : EncodeCorrect D eval commit constraints encode) (s : DecidedStatement D commit)
    (h1 : 22 ≤ (constraints s).m) (h2 : (constraints s).m ≤ 35) :
    Completeness D eval commit constraints encode lagrange skip pinned packing ω node leaf saltBits low s
      (uniformDraws everyNumber saltBits (constraints s)) ((uniformDraws everyNumber saltBits (constraints s)).length / 2 ^ 122) :=
  fun x a rel => (completeness_at ω node leaf saltBits low D eval commit constraints encode correct s h1 h2 x a rel).trans
    (by rw [show (2 : ℕ) ^ 128 = 2 ^ 6 * 2 ^ 122 by norm_num]; exact share_le (by omega) (by norm_num))

/-- **Masked Flock at the deployed field, as a power of two**: at every m from 25 to 35, at most 2^-122 of the draws, and
    those where the mask slot's rank test fails. -/
theorem masked_completeness_at_pow (padding : F128) (tauLeaf : Word → List Bool → Digest) (point : ℕ → F128)
    (slot : DecidedStatement D commit → MaskSlot) (correct : EncodeCorrect D eval commit constraints encode)
    (s : DecidedStatement D commit) (unread : (slot s).Unread (constraints s)) (h1 : 25 ≤ (constraints s).m)
    (h2 : (constraints s).m ≤ 35) (tapes : List (MaskedTape F128 (constraints s)))
    (long : ∀ t ∈ tapes, tapeBits saltBits (constraints s) ≤ t.salts.length)
    (padded : ∀ t ∈ tapes, ∀ r, (t.pads r).Salted saltBits) :
    MaskedCompleteness D eval commit constraints encode slot lagrange skip pinned packing ω padding node leaf tauLeaf
      saltBits point low s (maskedUniformDraws everyNumber tapes) ((maskedUniformDraws everyNumber tapes).length / 2 ^ 122 +
        hits (maskedUniformDraws everyNumber tapes) (RankFails packing pinned (slot s))) :=
  fun x a rel => (masked_completeness_at ω node leaf saltBits low D eval commit constraints encode padding tauLeaf point slot
    correct s unread h1 h2 tapes long padded x a rel).trans (Nat.add_le_add_right
    (by rw [show ((2 : ℕ) ^ 128) ^ 2 = 2 ^ 134 * 2 ^ 122 by norm_num]; exact share_le (by omega) (by norm_num)) _)

end Constructions.FlockTyped.Deployed
