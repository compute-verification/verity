import Proofs.Constructions.FlockTyped.MaskedHonestLaw
import Proofs.Constructions.FlockTyped.StatementCompleteness

/-! **Completeness of the masked conversation's run**: against coins of the deployed lengths, where masked Flock
accepts the masked session the masked honest prover's run is accepted (`masked_honest_verdict`, from `masked_run_law`
and `masked_honest_law`); so over draws of such coins the run is complete within masked Flock's error
(`masked_conversation_complete`), and at a circuit statement within `masked_statement_complete`'s
(`Deployed.masked_conversation_statement_complete`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Rounds Rounds.Execution Common

section run
variable {E Digest : Type} (coin : Codec E) (numberBits : Nat) (digest : Codec Digest) (digestBits : Nat)
  {Op : Nat → Type} {Blind : Type} {width : Nat} (D : CircuitDescription Op) (eval : ∀ {n}, Op n → Bits n → Bool)
  (commit : Commitment Blind width) (constraints : DecidedStatement D commit → Constraints)
  (encode : (s : DecidedStatement D commit) → Opening D (Blind := Blind) → Table (constraints s))
  (slot : DecidedStatement D commit → MaskSlot)
  [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] [DecidableEq E] [DecidableEq Digest] [Inhabited Digest]
  (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E) (packing : Packing E) (ω : Nat → E)
  (padding : E) (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest)
  (tauLeaf : Word → List Bool → Digest) (saltBits : Nat) (point : Nat → E) (low : E → Nat)

/-- **The masked honest prover's verdict**: against coins of the deployed lengths, where the masked session is sent
and masked Flock accepts it, the masked honest prover's run is accepted. -/
theorem masked_honest_verdict (codecs : Codecs coin numberBits digest digestBits) (s : DecidedStatement D commit)
    (lo : 25 ≤ (constraints s).m) (hi : (constraints s).m ≤ 35) (a : Opening D (Blind := Blind))
    (tape : MaskedTape E (constraints s)) (c : MaskedSessionCoins E (constraints s)) (fit : c.Fit)
    {m : MaskedSessionResponse Digest E (constraints s)}
    (sent : maskedSession D commit constraints encode slot lagrange skip pinned packing ω padding node leaf tauLeaf saltBits
      point low s a tape c = some m)
    (ok : maskedFlock D commit constraints lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low s m c =
      true) :
    maskedVerdictAt coin numberBits digest digestBits D commit constraints lagrange skip pinned packing ω padding node leaf
      tauLeaf saltBits point low s (maskedHonestProver coin numberBits digest digestBits D commit constraints encode slot
        lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low s a tape) c = some [true] := by
  unfold maskedSession at sent
  split at sent
  · cases sent
  next free =>
  have st : c.stops packing pinned (slot s) = false := by
    simp only [maskedStops, Bool.or_eq_true, not_or, Bool.not_eq_true] at free
    exact free.1
  rw [masked_run_law coin numberBits digest digestBits D commit constraints lagrange skip pinned packing ω padding node leaf
      tauLeaf saltBits point low s _ c codecs fit,
    masked_honest_law coin numberBits digest digestBits D commit constraints encode slot lagrange skip pinned packing ω
      padding node leaf tauLeaf saltBits point low s a tape c codecs lo hi fit, st]
  simp only [Bool.false_eq_true, ite_false, Option.any_some]
  rw [Option.some.inj sent]
  exact ok

/-- **Completeness on the run, from masked Flock's**: over draws of coins of the deployed lengths, the masked honest
prover's run is complete within the error masked Flock is complete within. -/
theorem masked_conversation_complete (codecs : Codecs coin numberBits digest digestBits) (s : DecidedStatement D commit)
    (lo : 25 ≤ (constraints s).m) (hi : (constraints s).m ≤ 35)
    (draws : List (MaskedTape E (constraints s) × MaskedSessionCoins E (constraints s))) (fits : ∀ d ∈ draws, d.2.Fit)
    (ε : Nat)
    (maskedComplete : MaskedCompleteness D eval commit constraints encode slot lagrange skip pinned packing ω padding node
      leaf tauLeaf saltBits point low s draws ε) :
    MaskedConversationCompleteness coin numberBits digest digestBits D eval commit constraints encode slot lagrange skip
      pinned packing ω padding node leaf tauLeaf saltBits point low s draws ε := by
  intro x a rel
  refine Nat.le_trans (hits.mono_mem draws fun d mem rejected => ?_) (maskedComplete x a rel)
  intro accepted
  apply rejected
  dsimp only [id] at accepted ⊢
  obtain ⟨m, sent, ok⟩ := Option.map_eq_some_iff.mp accepted
  exact masked_honest_verdict coin numberBits digest digestBits D commit constraints encode slot lagrange skip pinned
    packing ω padding node leaf tauLeaf saltBits point low codecs s lo hi a d.1 d.2 (fits d mem) sent ok

end run

namespace Deployed
open _root_.Flock (F128)

variable {Digest : Type} (coin : Codec F128) (numberBits : Nat) (digest : Codec Digest) (digestBits : Nat)
  {D : CircuitDescription RowOp} {blindBits width : ℕ} {commit : Commitment (Bits blindBits) width}
  (C : CommitmentCircuit commit) (s : DecidedStatement D commit)
  (ω : ℕ → F128) [Inhabited Digest] [DecidableEq Digest] (node : Digest → Digest → Digest)
  (leaf : List Word → List Bool → Digest) (saltBits : ℕ) (low : F128 → ℕ)

/-- **The masked conversation is complete for circuit statements**: on codecs that write numbers and digests of their
widths and read them back, over any tapes that hold the salts, the masked honest prover's run of masked Flock's
conversation at a circuit statement, through its constraints, is accepted on all but 2^-122 of the uniform draws and
those where the mask slot's rank test fails. -/
theorem masked_conversation_statement_complete (codecs : Codecs coin numberBits digest digestBits) (least : ℕ)
    (large : 25 ≤ least) (small : least ≤ 35) (fits : (maskSlot C s).start + 2 ^ maskLog ≤ 2 ^ 35)
    (padding : F128) (tauLeaf : Word → List Bool → Digest) (point : ℕ → F128)
    (tapes : List (MaskedTape F128 (constraints C s least)))
    (long : ∀ t ∈ tapes, tapeBits saltBits (constraints C s least) ≤ t.salts.length) :
    MaskedConversationCompleteness coin numberBits digest digestBits D RowOp.eval commit (constraints C · least)
      (encode C · least) (maskSlot C) lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low s
      (maskedUniformDraws everyNumber tapes)
      ((maskedUniformDraws everyNumber tapes).length / 2 ^ 122 +
        hits (maskedUniformDraws everyNumber tapes) (RankFails packing pinned (maskSlot C s))) :=
  masked_conversation_complete coin numberBits digest digestBits D RowOp.eval commit (constraints C · least)
    (encode C · least) (maskSlot C) lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low codecs s
    (le_constraints_m C s large) ((constraints_m_le C s (by norm_num)).mpr ⟨small, fits⟩) _
    (fun d mem => ⟨(drawn_maskedUniform saltBits tapes long d mem).1, (drawn_maskedUniform saltBits tapes long d mem).2.1⟩)
    _ (masked_statement_complete C s ω node leaf saltBits low least large small fits padding tauLeaf point tapes long)

end Deployed

end Constructions.FlockTyped
