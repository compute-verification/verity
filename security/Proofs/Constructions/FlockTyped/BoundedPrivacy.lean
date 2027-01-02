module
public import Proofs.Core.Game.BoundedRetry
public import Proofs.Constructions.FlockTyped.LearnChallenges

/-! Bounded simulation with committed challenges. The public parameters
k and n limit calls to the two samplers, independent of how the verifier
chooses when to stop. This counts calls, leaving their time cost separate. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Verity.Security Rounds Rounds.Execution Common Endpoint
open _root_.Flock (F128)
open scoped ENNReal
variable {D : CircuitDescription RowOp} {blindBits width : ℕ}
  {commit : Commitment (Bits blindBits) width} (C : CommitmentCircuit commit)
  (s : DecidedStatement D commit) (least : Nat) {A T : Type}

local notation "shape" => constraints C s least
local notation "Witness" => Opening D (Blind := Bits blindBits)
local notation "Tape" => Window F128 shape (maskSlot C s) 1536

/-- Sample a public dummy session and retain its delivered challenges.
Race fresh dummy sessions against fixed-tape trials at the same verifier state. -/
noncomputable def cappedLog (dummy : Witness) (q : Endpoint Party Bool A) (stop : A) (k n : Nat) :=
  Race.capped (PMF.uniformOfFintype (Tape)) (deliveredCount C s least dummy q)
    (fun r => prefixTrial C s least dummy q stop (maskedChallenges C s least dummy q r)) [] k n

theorem cappedLog_close (dummy : Witness) (q : Endpoint Party Bool A) (stop : A) (k n : Nat) :
    StatClose (k * (↑(maskedChallengeBits (shape) + 1) * (2 : ℝ≥0∞)) / (n + 1))
      (retryLog C s least dummy q stop k) (cappedLog C s least dummy q stop k n) := by
  rw [← Fintype.card_fin (maskedChallengeBits (shape) + 1)]
  exact Race.capped_close (PMF.uniformOfFintype (Tape))
      (fun r => by rw [PMF.uniformOfFintype_apply]; exact ENNReal.inv_ne_zero.mpr (ENNReal.natCast_ne_top _))
      (deliveredCount C s least dummy q)
      (fun r => prefixTrial C s least dummy q stop (maskedChallenges C s least dummy q r)) [] k n

/-- One shared prior, one initial sample, at most k × n further draws,
then replay of the entire framed view. No stopping probabilities are inputs. -/
noncomputable def cappedSimulator {M : Type} (size : Nat) (receipt : T → Nat → M)
    (check : Nat → M → Bool → List Bool → Bool) (dummy : Witness)
    (prior : PMF T) (q : T → Endpoint Party Bool A) (k n : Nat) :=
  replayChecked size receipt check prior q fun peer => cappedLog C s least dummy peer none k n

/-- Uniform in the supported witness. The verifier may stop during an
opening, refuse a request, or issue malformed bits. The first three terms
are the expected-time guarantee. The last term pays for the finite cap. -/
theorem checked_capped_simulation {M : Type} (size : Nat) (receipt : T → Nat → M)
    (check : Nat → M → Bool → List Bool → Bool)
    {δ τ : ℝ≥0∞} (hide : Claims.Hm96Hiding deployedLeaf.My deployedLeaf.cs δ)
    (large : 25 ≤ least) (small : least ≤ 35) (blocks : blockLog C s + 3 ≤ least)
    (dummy : Witness) (prior : PMF T) (q : T → Endpoint Party Bool A)
    (k n : Nat) (pos : τ ≠ 0) (fin : τ ≠ ⊤)
    (a : Witness) (rel : Relation D RowOp.eval commit s.toCircuitStatement a) :
    let α := prefixError C s least δ
    let ε := max α (logError δ)
    let risk := (openingExperiment C s least size receipt check dummy prior q).toOuterMeasure
      (Verity.Commitment.equivocation check)
    StatClose ((2⁻¹ : ℝ≥0∞)^k + ↑(maskedChallengeBits (shape) + 1) * (ε + ε + α + τ) + risk / τ +
        k * (↑(maskedChallengeBits (shape) + 1) * (2 : ℝ≥0∞)) / (n + 1))
      (checkedExecution C s least size receipt check prior q a)
      (cappedSimulator C s least size receipt check dummy prior q k n) := by
  intro α ε risk
  refine (checked_retry_simulation C s least size receipt check hide large small blocks
    dummy prior q k pos fin a rel).trans ?_
  unfold retrySimulator cappedSimulator replayChecked
  apply StatClose.bind_right
  intro t
  exact (cappedLog_close C s least dummy _ none k n).map _

end Constructions.FlockTyped.Deployed
