import Proofs.Constructions.FlockTyped.HonestLaw
import Proofs.Constructions.FlockTyped.ConversationLaw
import Proofs.Constructions.FlockTyped.StatementCompleteness

/-! **Completeness of the conversation's run**: against coins of the schedule's lengths, the honest prover's run is
accepted exactly where `flock` accepts the honest session (`honest_verdict`, from `run_law` and `honest_law`); so over
draws of such coins the run is complete within Flock's error (`conversation_complete`), and at a circuit statement,
through the statement's constraints, on all but 2^-122 of the uniform draws (`conversation_statement_complete`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Rounds Rounds.Execution Common

section run
variable {E Digest : Type} (coin : Codec E) (numberBits : Nat) (digest : Codec Digest) (digestBits : Nat)
  {Op : Nat → Type} {Blind : Type} {width : Nat} (D : CircuitDescription Op) (eval : ∀ {n}, Op n → Bits n → Bool)
  (commit : Commitment Blind width) (constraints : DecidedStatement D commit → Constraints)
  (encode : (s : DecidedStatement D commit) → Opening D (Blind := Blind) → Table (constraints s))
  [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] [DecidableEq E] [DecidableEq Digest] [Inhabited Digest]
  (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E) (packing : Packing E)
  (ω : Nat → E) (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest) (saltBits : Nat)
  (low : E → Nat)

/-- **The honest prover's verdict**: against coins of the schedule's lengths, its run is accepted exactly where `flock`
accepts the honest session. -/
theorem honest_verdict (codecs : Codecs coin numberBits digest digestBits) (s : DecidedStatement D commit)
    (lo : 22 ≤ (constraints s).m) (hi : (constraints s).m ≤ 35) (a : Opening D (Blind := Blind)) (tape : List Bool)
    (c : SessionCoins E (constraints s)) (fit : c.Fit) :
    verdictAt coin numberBits digest digestBits D commit constraints lagrange skip pinned packing ω node leaf saltBits low
        s (honestProver coin numberBits digest digestBits D commit constraints encode lagrange skip pinned packing ω node
          leaf saltBits low s a tape) c = some [true] ↔
      flock (lagrange := lagrange) (skip := skip) (pinned := pinned) (packing := packing) (ω := ω) (node := node)
        (leaf := leaf) (saltBits := saltBits) (low := low) (D := D) (commit := commit) (constraints := constraints) s
        (session (lagrange := lagrange) (skip := skip) (pinned := pinned) (packing := packing) (ω := ω) (node := node)
          (leaf := leaf) (saltBits := saltBits) (low := low) (D := D) (commit := commit) (constraints := constraints)
          (encode := encode) s a tape c) c = true := by
  rw [run_law coin numberBits digest digestBits D commit constraints lagrange skip pinned packing ω node leaf saltBits low
      s _ c codecs fit,
    honest_law coin numberBits digest digestBits D commit constraints encode lagrange skip pinned packing ω node leaf
      saltBits low s a tape c codecs lo hi fit]
  simp

/-- **Completeness on the run, from Flock's**: over draws of coins of the schedule's lengths, the honest prover's run is
complete within the error `flock` is complete within. -/
theorem conversation_complete (codecs : Codecs coin numberBits digest digestBits) (s : DecidedStatement D commit)
    (lo : 22 ≤ (constraints s).m) (hi : (constraints s).m ≤ 35)
    (draws : List (List Bool × SessionCoins E (constraints s))) (fits : ∀ d ∈ draws, d.2.Fit) (ε : Nat)
    (flockComplete : Completeness D eval commit constraints encode lagrange skip pinned packing ω node leaf saltBits low s
      draws ε) :
    ConversationCompleteness coin numberBits digest digestBits D eval commit constraints encode lagrange skip pinned
      packing ω node leaf saltBits low s draws ε := by
  intro x a rel
  refine le_of_eq_of_le ?_ (flockComplete x a rel)
  unfold hits
  refine List.countP_congr fun d mem => ?_
  simp only [decide_eq_true_eq]
  exact not_congr (honest_verdict coin numberBits digest digestBits D commit constraints encode lagrange skip pinned
    packing ω node leaf saltBits low codecs s lo hi a d.1 d.2 (fits d mem))

end run

namespace Deployed
open _root_.Flock (F128)

variable {E Digest : Type} (coin : Codec F128) (numberBits : Nat) (digest : Codec Digest) (digestBits : Nat)
  {D : CircuitDescription RowOp} {blindBits width : ℕ} {commit : Commitment (Bits blindBits) width}
  (C : CommitmentCircuit commit) (s : DecidedStatement D commit)
  (ω : ℕ → F128) [Inhabited Digest] [DecidableEq Digest] (node : Digest → Digest → Digest)
  (leaf : List Word → List Bool → Digest) (saltBits : ℕ) (low : F128 → ℕ)

/-- **The conversation is complete for circuit statements**: on codecs that write numbers and digests of their widths
and read them back, the honest prover's run of Flock's conversation at a circuit statement, through its constraints, is
accepted on all but 2^-122 of the uniform draws. -/
theorem conversation_statement_complete (codecs : Codecs coin numberBits digest digestBits) (least : ℕ)
    (large : 22 ≤ least) (small : least ≤ 35) (fits : (maskSlot C s).start + 2 ^ maskLog ≤ 2 ^ 35) :
    ConversationCompleteness coin numberBits digest digestBits D RowOp.eval commit (constraints C · least)
      (encode C · least) lagrange skip pinned packing ω node leaf saltBits low s
      (uniformDraws everyNumber saltBits (constraints C s least))
      ((uniformDraws everyNumber saltBits (constraints C s least)).length / 2 ^ 122) :=
  conversation_complete coin numberBits digest digestBits D RowOp.eval commit (constraints C · least) (encode C · least)
    lagrange skip pinned packing ω node leaf saltBits low codecs s (le_constraints_m C s large)
    ((constraints_m_le C s (by norm_num)).mpr ⟨small, fits⟩) _
    (fun d mem => ⟨(drawn_uniform saltBits _ d mem).1, (drawn_uniform saltBits _ d mem).2.1⟩) _
    (statement_complete C s ω node leaf saltBits low least large small fits)

end Deployed

end Constructions.FlockTyped
