module

public import Proofs.Constructions.FlockTyped.StatementLaw
public import Proofs.Constructions.FlockTyped.StatementMask
public import Proofs.Constructions.FlockTyped.CompletenessAt

/-! Flock's and masked Flock's completeness for circuit statements, at the deployed field: the honest session of an
opening that satisfies the statement is rejected on at most 2^-122 of the draws (`statement_complete`,
`masked_statement_complete`). The constraints, the table and the mask slot are `constraints`, `encode` and `maskSlot`.
What is left to ask is decidable: that `least` is in Flock's range, that the columns of the circuit and its ports fit
in 2^35 bits, and, masked, that each tape holds the salts. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Verity.Security
open _root_.Flock (F128)

variable {D : CircuitDescription RowOp} {blindBits width : ℕ} {commit : Commitment (Bits blindBits) width}
  (C : CommitmentCircuit commit) (s : DecidedStatement D commit)
  (ω : ℕ → F128) {Digest : Type} [Inhabited Digest] [DecidableEq Digest] (node : Digest → Digest → Digest)
  (leaf : List Word → List Bool → Digest) (saltBits : ℕ) (low : F128 → ℕ)

/-- **Flock is complete for circuit statements**: Flock accepts the honest session of an opening that satisfies s on all
    but 2^-122 of the uniform draws. -/
theorem statement_complete (least : ℕ) (large : 22 ≤ least) (small : least ≤ 35)
    (fits : (maskSlot C s).start + 2 ^ maskLog ≤ 2 ^ 35) :
    Completeness D RowOp.eval commit (constraints C · least) (encode C · least) lagrange skip pinned packing ω node leaf
      saltBits low s (uniformDraws everyNumber saltBits (constraints C s least))
      ((uniformDraws everyNumber saltBits (constraints C s least)).length / 2 ^ 122) :=
  completeness_at_pow ω node leaf saltBits low D RowOp.eval commit (constraints C · least) (encode C · least)
    (encode_correct C least) s (le_constraints_m C s large) ((constraints_m_le C s (by norm_num)).mpr ⟨small, fits⟩)

/-- **Masked Flock is complete for circuit statements**: over any tapes that hold the salts (`MaskedTape.Holds`),
    masked Flock accepts the honest session of an opening that satisfies s on all but 2^-122 of the uniform draws and
    those where the mask slot's rank test fails. -/
theorem masked_statement_complete (least : ℕ) (large : 25 ≤ least) (small : least ≤ 35)
    (fits : (maskSlot C s).start + 2 ^ maskLog ≤ 2 ^ 35)
    (padding : F128) (tauLeaf : Word → List Bool → Digest) (point : ℕ → F128)
    (tapes : List (MaskedTape F128 (constraints C s least)))
    (held : ∀ t ∈ tapes, t.Holds saltBits) :
    MaskedCompleteness D RowOp.eval commit (constraints C · least) (encode C · least) (maskSlot C) lagrange skip pinned
      packing ω padding node leaf tauLeaf saltBits point low s (maskedUniformDraws everyNumber tapes)
      ((maskedUniformDraws everyNumber tapes).length / 2 ^ 122 +
        hits (maskedUniformDraws everyNumber tapes) (RankFails packing pinned (maskSlot C s))) :=
  masked_completeness_at_pow ω node leaf saltBits low D RowOp.eval commit (constraints C · least) (encode C · least) padding
    tauLeaf point (maskSlot C) (encode_correct C least) s (maskSlot_unread C s least) (le_constraints_m C s large)
    ((constraints_m_le C s (by norm_num)).mpr ⟨small, fits⟩) tapes held

end Constructions.FlockTyped.Deployed
