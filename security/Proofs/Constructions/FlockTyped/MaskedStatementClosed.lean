import Proofs.Constructions.FlockTyped.RankCount
import Proofs.Constructions.FlockTyped.MaskedConversationCompleteness

/-! Masked Flock's completeness for circuit statements with a closed error: the statement's mask slot is aligned, of
2^13 bits and inside the block by construction, so at 1024 words or more the rank test's count is `rankFails_count`'s,
and the honest masked session, and the masked honest prover's run of the conversation, are rejected on at most
2^-122 + 4·m·2^-128 of the uniform draws (`masked_statement_complete_closed`,
`masked_conversation_statement_complete_closed`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Verity.Security
open _root_.Flock (F128)

variable {Digest : Type} (coin : Codec F128) (numberBits : Nat) (digest : Codec Digest) (digestBits : Nat)
  {D : CircuitDescription RowOp} {blindBits width : ℕ} {commit : Commitment (Bits blindBits) width}
  (C : CommitmentCircuit commit) (s : DecidedStatement D commit)
  (ω : ℕ → F128) [Inhabited Digest] [DecidableEq Digest] (node : Digest → Digest → Digest)
  (leaf : List Word → List Bool → Digest) (saltBits : ℕ) (low : F128 → ℕ)

/-- The statement's mask slot lies inside the block. -/
theorem maskSlot_inside (least : ℕ) :
    (maskSlot C s).start + 2 ^ (maskSlot C s).log ≤ 2 ^ (constraints C s least).kLog :=
  (le_logUp _).trans (Nat.pow_le_pow_right (by norm_num) (le_max_right _ _))

/-- **The rank test's count at a circuit statement** (a check on the parameters: 1024 slot words or more): it fails on at
    most 4·m in 2^128 of the uniform draws. -/
theorem rankFails_le (least : ℕ) (tapes : List (MaskedTape F128 (constraints C s least)))
    (many : 1024 ≤ ((maskSlot C s).words (constraints C s least)).length) :
    hits (maskedUniformDraws everyNumber tapes) (RankFails packing pinned (maskSlot C s)) ≤
      4 * (constraints C s least).m * (maskedUniformDraws everyNumber tapes).length / 2 ^ 128 :=
  hits.of_rate _ (by positivity) (length_everyNumber ▸
    rankFails_count _ _ tapes ⟨_, rfl⟩ (maskSlot_inside C s least) (le_refl _) many)

/-- **Masked Flock is complete for circuit statements, with a closed error** (checks on the parameters: `least` from 25
    to 35, the columns within 2^35 bits, 1024 slot words or more; checks on the draws: each tape holds the salts, and
    its pads' salts have `saltBits` bits): masked Flock accepts the honest session of an opening that satisfies s on all
    but 2^-122 + 4·m·2^-128 of the uniform draws. -/
theorem masked_statement_complete_closed (least : ℕ) (large : 25 ≤ least) (small : least ≤ 35)
    (fits : (maskSlot C s).start + 2 ^ maskLog ≤ 2 ^ 35)
    (many : 1024 ≤ ((maskSlot C s).words (constraints C s least)).length)
    (padding : F128) (tauLeaf : Word → List Bool → Digest) (point : ℕ → F128)
    (tapes : List (MaskedTape F128 (constraints C s least)))
    (long : ∀ t ∈ tapes, tapeBits saltBits (constraints C s least) ≤ t.salts.length)
    (padded : ∀ t ∈ tapes, ∀ r, (t.pads r).Salted saltBits) :
    MaskedCompleteness D RowOp.eval commit (constraints C · least) (encode C · least) (maskSlot C) lagrange skip pinned
      packing ω padding node leaf tauLeaf saltBits point low s (maskedUniformDraws everyNumber tapes)
      ((maskedUniformDraws everyNumber tapes).length / 2 ^ 122 +
        4 * (constraints C s least).m * (maskedUniformDraws everyNumber tapes).length / 2 ^ 128) :=
  fun x a rel => (masked_statement_complete C s ω node leaf saltBits low least large small fits padding tauLeaf point
    tapes long padded x a rel).trans (Nat.add_le_add_left (rankFails_le C s least tapes many) _)

/-- **The masked conversation is complete for circuit statements, with a closed error** (no assumption on the codecs
    but that they write numbers and digests of their widths and read them back; checks on the parameters and the draws
    as `masked_statement_complete_closed`'s): the masked honest prover's run of masked Flock's conversation is accepted
    on all but 2^-122 + 4·m·2^-128 of the uniform draws. -/
theorem masked_conversation_statement_complete_closed (codecs : Codecs coin numberBits digest digestBits) (least : ℕ)
    (large : 25 ≤ least) (small : least ≤ 35) (fits : (maskSlot C s).start + 2 ^ maskLog ≤ 2 ^ 35)
    (many : 1024 ≤ ((maskSlot C s).words (constraints C s least)).length)
    (padding : F128) (tauLeaf : Word → List Bool → Digest) (point : ℕ → F128)
    (tapes : List (MaskedTape F128 (constraints C s least)))
    (long : ∀ t ∈ tapes, tapeBits saltBits (constraints C s least) ≤ t.salts.length)
    (padded : ∀ t ∈ tapes, ∀ r, (t.pads r).Salted saltBits) :
    MaskedConversationCompleteness coin numberBits digest digestBits D RowOp.eval commit (constraints C · least)
      (encode C · least) (maskSlot C) lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low s
      (maskedUniformDraws everyNumber tapes)
      ((maskedUniformDraws everyNumber tapes).length / 2 ^ 122 +
        4 * (constraints C s least).m * (maskedUniformDraws everyNumber tapes).length / 2 ^ 128) :=
  fun x a rel => (masked_conversation_statement_complete coin numberBits digest digestBits C s ω node leaf saltBits low
    codecs least large small fits padding tauLeaf point tapes long padded x a rel).trans
    (Nat.add_le_add_left (rankFails_le C s least tapes many) _)

end Constructions.FlockTyped.Deployed
