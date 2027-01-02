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
  Race.counted (PMF.uniformOfFintype (Tape)) (deliveredCount C s least dummy q)
    (fun r => prefixTrial C s least dummy q stop (maskedChallenges C s least dummy q r)) [] k n

theorem cappedLog_close (dummy : Witness) (q : Endpoint Party Bool A) (stop : A) (k n : Nat) :
    StatClose (k * (↑(maskedChallengeBits (shape) + 1) * (2 : ℝ≥0∞)) / (n + 1))
      (retryLog C s least dummy q stop k) ((cappedLog C s least dummy q stop k n).map Prod.fst) := by
  rw [← Fintype.card_fin (maskedChallengeBits (shape) + 1),cappedLog,Race.counted_result]
  exact Race.capped_close (PMF.uniformOfFintype (Tape))
      (fun r => by rw [PMF.uniformOfFintype_apply]; exact ENNReal.inv_ne_zero.mpr (ENNReal.natCast_ne_top _))
      (deliveredCount C s least dummy q)
      (fun r => prefixTrial C s least dummy q stop (maskedChallenges C s least dummy q r)) [] k n

/-- One shared prior, one initial sample, at most k × n further draws,
then replay of the entire framed view. The second component records only
the simulator's private call count. No stopping probabilities are inputs. -/
noncomputable def cappedSimulator {M : Type} (size : Nat) (receipt : T → Nat → M)
    (check : Nat → M → Bool → List Bool → Bool) (dummy : Witness)
    (prior : PMF T) (q : T → Endpoint Party Bool A) (k n : Nat) :=
  replayChecked size receipt check prior q fun peer view =>
    (cappedLog C s least dummy peer none k n).map (Prod.map view id)

/-- The expected number of dummy sessions and fixed-tape trials.
Prior sampling and final replay occur once each, outside these loops. -/
theorem cappedSimulator_calls {M : Type} (size : Nat) (receipt : T → Nat → M)
    (check : Nat → M → Bool → List Bool → Bool) (dummy : Witness)
    (prior : PMF T) (q : T → Endpoint Party Bool A) (k n : Nat) :
    Race.calls (cappedSimulator C s least size receipt check dummy prior q k n) ≤
      1 + k * (↑(maskedChallengeBits (shape) + 1) * (2 : ℝ≥0∞)) := by
  let bound := 1 + k * (↑(maskedChallengeBits (shape) + 1) * (2 : ℝ≥0∞))
  have h : (∑' t, prior t * bound) = bound := by
    rw [ENNReal.tsum_mul_right,prior.tsum_coe,one_mul]
  have localBound (p : Endpoint Party Bool (Option Unit)) (f : List (Party × Bool) →
      T × Interruptions Party Bool A) :
      Race.calls ((cappedLog C s least dummy p none k n).map (Prod.map f id)) ≤ bound := by
    rw [Race.calls_map]
    change Race.calls (cappedLog C s least dummy p none k n) ≤ bound
    unfold bound
    rw [← Fintype.card_fin (maskedChallengeBits (shape) + 1)]
    unfold cappedLog
    exact Race.counted_calls ..
  unfold cappedSimulator replayChecked
  rw [Race.calls_bind]
  exact (ENNReal.tsum_le_tsum fun t => mul_le_mul_right (localBound _ _) (prior t)).trans_eq h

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
      ((cappedSimulator C s least size receipt check dummy prior q k n).map Prod.fst) := by
  intro α ε risk
  refine (checked_retry_simulation C s least size receipt check hide large small blocks
    dummy prior q k pos fin a rel).trans ?_
  unfold retrySimulator cappedSimulator replayChecked
  rw [PMF.map_bind]
  apply StatClose.bind_right
  intro t
  have project {V W : Type} {p : PMF V} {r : PMF (V × Nat)} {e : ℝ≥0∞}
      (h : StatClose e p (r.map Prod.fst)) (view : V → W) :
      StatClose e (p.map view) ((r.map (Prod.map view id)).map Prod.fst) := by
    have hv := h.map view
    rw [PMF.map_comp] at hv ⊢
    exact hv
  exact project (cappedLog_close C s least dummy _ none k n) _

/-- A single finite sampler for every supported witness. Allowing a
large cutoff makes the truncation loss exponentially small in k, with
the same linear mean number of calls. No lower bound on the probability
of reaching an opening or completing a challenge is required. -/
theorem checked_expected_simulation {M : Type} (size : Nat) (receipt : T → Nat → M)
    (check : Nat → M → Bool → List Bool → Bool)
    {δ τ : ℝ≥0∞} (hide : Claims.Hm96Hiding deployedLeaf.My deployedLeaf.cs δ)
    (large : 25 ≤ least) (small : least ≤ 35) (blocks : blockLog C s + 3 ≤ least)
    (dummy : Witness) (prior : PMF T) (q : T → Endpoint Party Bool A)
    (k : Nat) (pos : τ ≠ 0) (fin : τ ≠ ⊤) :
    let L := maskedChallengeBits (shape) + 1
    let sim := cappedSimulator C s least size receipt check dummy prior q k (Race.cutoff L k)
    let α := prefixError C s least δ
    let ε := max α (logError δ)
    let risk := (openingExperiment C s least size receipt check dummy prior q).toOuterMeasure
      (Verity.Commitment.equivocation check)
    Race.calls sim ≤ 1 + k * (L * (2 : ℝ≥0∞)) ∧
      ∀ a, Relation D RowOp.eval commit s.toCircuitStatement a →
        StatClose ((2⁻¹ : ℝ≥0∞)^k + L * (ε + ε + α + τ) + risk / τ + (2⁻¹ : ℝ≥0∞)^k)
          (checkedExecution C s least size receipt check prior q a) (sim.map Prod.fst) := by
  intro L sim α ε risk
  refine ⟨cappedSimulator_calls C s least size receipt check dummy prior q k _, ?_⟩
  intro a rel
  exact (checked_capped_simulation C s least size receipt check hide large small blocks
    dummy prior q k (Race.cutoff L k) pos fin a rel).mono (add_le_add le_rfl (Race.cutoff_error L k))

section
variable {M : Type} (first : Endpoint Party Bool (Option (Nat → M))) (size : Nat)
    (check : Nat → M → Bool → List Bool → Bool) (prior : PMF T) (q : T → Endpoint Party Bool A)

/-- All interruptions, including the residual verifier, are a public
function of its prior and one view of the checked continuation. No
cryptographic assumption or correctness of the prefix is used. -/
theorem postedExecution_eq (a : Witness) :
    let after := fun t => (runAgainst prover verifier first (q t)).getD (none,q t)
    let receipt := fun t i => (after t).1.map (fun f => f i)
    let valid := fun i (x : Option M) b w => x.any fun m => check i m b w
    let peer := fun t => (after t).2
    let observe := replayView prover verifier (prependLog prover verifier first) q
    postedExecution C s least first size check prior q a =
      (checkedExecution C s least size receipt valid prior peer a).map observe := by
  intro after receipt valid peer observe
  unfold postedExecution checkedExecution
  rw [PMF.map_bind]
  apply congrArg (PMF.bind prior)
  funext t
  rw [PMF.map_comp]
  apply congrArg (PMF.map · (PMF.uniformOfFintype (Tape)))
  funext r
  exact (posted_view first size check q t (fun _ => maskedBits C s least a r)).symm

/-- Include the commitment exchange in the simulated view, even if the
peer stops mid-frame. The prefix can be run locally from the sampled
verifier state. Its residual endpoint drives all trials at that state.
The bound counts sampler calls. Prefix execution and replay cost extra. -/
theorem posted_expected_simulation
    {δ τ : ℝ≥0∞} (hide : Claims.Hm96Hiding deployedLeaf.My deployedLeaf.cs δ)
    (large : 25 ≤ least) (small : least ≤ 35) (blocks : blockLog C s + 3 ≤ least)
    (dummy : Witness) (k : Nat) (pos : τ ≠ 0) (fin : τ ≠ ⊤) :
    let after := fun t => (runAgainst prover verifier first (q t)).getD (none,q t)
    let receipt := fun t i => (after t).1.map (fun f => f i)
    let valid := fun i (x : Option M) b w => x.any fun m => check i m b w
    let peer := fun t => (after t).2
    let observe := replayView prover verifier (prependLog prover verifier first) q
    let L := maskedChallengeBits (shape) + 1
    let sim := (cappedSimulator C s least size receipt valid dummy prior peer k
      (Race.cutoff L k)).map (Prod.map observe id)
    let α := prefixError C s least δ
    let ε := max α (logError δ)
    let risk := (openingExperiment C s least size receipt valid dummy prior peer).toOuterMeasure
      (Verity.Commitment.equivocation valid)
    Race.calls sim ≤ 1 + k * (L * (2 : ℝ≥0∞)) ∧
      ∀ a, Relation D RowOp.eval commit s.toCircuitStatement a →
        StatClose ((2⁻¹ : ℝ≥0∞)^k + L * (ε + ε + α + τ) + risk / τ + (2⁻¹ : ℝ≥0∞)^k)
          (postedExecution C s least first size check prior q a) (sim.map Prod.fst) := by
  intro after receipt valid peer observe L sim α ε risk
  obtain ⟨cost,close⟩ := checked_expected_simulation C s least size receipt valid hide large small blocks
    dummy prior peer k pos fin
  constructor
  · unfold sim
    rw [Race.calls_map]
    exact cost
  intro a rel
  rw [postedExecution_eq]
  have transfer := (close a rel).map observe
  rw [PMF.map_comp] at transfer
  unfold sim
  rw [PMF.map_comp]
  exact transfer

end

end Constructions.FlockTyped.Deployed
