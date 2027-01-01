module
public import Proofs.Constructions.EndpointGuess
public import Proofs.Constructions.FlockTyped.SessionPrivacy
public import Proofs.Constructions.FlockTyped.MaskedChallengeTape

/-! Simulation against an adaptive bit verifier. The cost of guessing a
challenge path depends on the number of alternatives, including paths
that lead to refusals. No challenge distribution is assumed. -/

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
local notation "Draw" => FitCoins (E := F128) (constraints C s least)
local notation "Witness" => Opening D (Blind := Bits blindBits)
local notation "Tape" => Window F128 shape (maskSlot C s) 1536

variable {I : Type} [Fintype I] [Nonempty I] [DecidableEq I]

/-- Draw the prior state once. Trials reuse that state and sample fresh
simulation randomness. Replay the retained log with the original verifier,
including the verifier's actual pending offer at each interruption. -/
noncomputable def maskedSimulator (dummy : Witness) (prior : PMF T)
    (q : T → Endpoint Party Bool A) (stop : A) (paths : T → I → Draw)
    (pick : T → Message → I) (n : Nat) :=
  prior.bind fun t =>
    (guessLog prover verifier (q t) (pick t)
      (fun i => simulatedBitLog C s least dummy (q t) stop (paths t i)) n).map fun log =>
        replayView prover verifier (fun _ l => l) q (t,log)

theorem masked_challenge_bound (a : Witness) (r : Tape) (q : Endpoint Party Bool A) :
    (sentValues verifier (connect prover verifier (maskedBits C s least a r) q).1).length ≤
      maskedChallengeBits (shape) := by
  unfold maskedBits
  apply sentValues_answerTo_length prover verifier verifier_ne_prover.symm
  intro ans
  rw [masked_sends]
  rfl

/-- A simulation of the log at each prior state suffices for all
interruptions of the same masked session. -/
theorem maskedExecution_close (prior : PMF T) (q : T → Endpoint Party Bool A)
    (a : Witness) (sim : T → PMF (List (Party × Bool))) {ε : ℝ≥0∞}
    (close : ∀ t, StatClose ε ((PMF.uniformOfFintype (Tape)).map fun r =>
      (connect prover verifier (maskedBits C s least a r) (q t)).1) (sim t)) :
    StatClose ε (maskedExecution C s least prior q a)
      (prior.bind fun t => (sim t).map fun log => replayView prover verifier (fun _ l => l) q (t,log)) := by
  unfold maskedExecution
  apply StatClose.bind_right
  intro t
  rw [← zero_add ε]
  exact replayView_close prover verifier (PMF.uniformOfFintype (Tape))
    (fun r => peers verifier_ne_prover.symm (maskedBits C s least a r) (q t))
    (fun _ => peers_idle verifier_ne_prover.symm _ _) (fun _ l => l) q t (fun _ => rfl)
    _ (close t) ∅ (by simp) (fun _ _ => rfl)

/-- Charge the probability of missing the designated tape just once, even
when the number of trials is large. A prefix can match several tapes. -/
theorem adaptive_simulation {δ η : ℝ≥0∞}
    (hide : Claims.Hm96Hiding deployedLeaf.My deployedLeaf.cs δ)
    (large : 25 ≤ least) (small : least ≤ 35) (blocks : blockLog C s + 3 ≤ least)
    (dummy : Witness) (prior : PMF T) (q : T → Endpoint Party Bool A) (stop : A)
    (paths : T → I → Draw) (pick : T → Message → I) (n : Nat)
    (a : Witness) (rel : Relation D RowOp.eval commit s.toCircuitStatement a)
    (miss : ∀ t, (PMF.uniformOfFintype (Tape)).toOuterMeasure {r |
      let bs := sentValues verifier (connect prover verifier (maskedBits C s least a r) (q t)).1
      ¬ bs <+: maskedChallengeTape (shape) (paths t (pick t bs)).1} ≤ η) :
    StatClose ((1 - (Fintype.card I : ℝ≥0∞)⁻¹)^n +
      (η + Fintype.card I * max (prefixError C s least δ) (logError δ)))
      (maskedExecution C s least prior q a)
      (maskedSimulator C s least dummy prior q stop paths pick n) := by
  apply maskedExecution_close C s least prior q a
    (fun t => guessLog prover verifier (q t) (pick t)
      (fun i => simulatedBitLog C s least dummy (q t) stop (paths t i)) n)
  intro t
  exact guessLog_close prover verifier verifier_ne_prover.symm
    (PMF.uniformOfFintype (Tape)) (maskedBits C s least a) (q t) stop
    (fun i => maskedChallengeTape (shape) (paths t i).1) (pick t)
    (fun i => simulatedBitLog C s least dummy (q t) stop (paths t i)) n
    (fun i => simulatedBitLog_close C s least hide large small blocks dummy (q t) stop (paths t i) a rel)
    (fun r i => (masked_challenge_bound C s least a r (q t)).trans_eq
      (maskedChallengeTape_length _ _ (paths t i).2).symm) (miss t)

/-- One public simulator for all supported witnesses. Both the cutoff
and the set of paths may depend on the public statement. The cost premise
includes sampling the guesses, replay and computing the index. -/
theorem masked_simulated {Public Auditor : Type}
    (statement : Public → DecidedStatement D commit)
    (dummy : Public → Witness) (prior : Auditor → Public → PMF T)
    (peer : Auditor → Public → T → Endpoint Party Bool A) (stop : A)
    {Index : Public → Type} [∀ x, Fintype (Index x)] [∀ x, Nonempty (Index x)]
    [∀ x, DecidableEq (Index x)]
    (paths : Auditor → (x : Public) → T → Index x →
      FitCoins (E := F128) (constraints C (statement x) least))
    (pick : Auditor → (x : Public) → T → Message → Index x) (trials : Public → Nat)
    (efficient : (Public → PMF (T × Interruptions Party Bool A)) → Prop)
    (cost : ∀ v, efficient (fun x => maskedSimulator C (statement x) least (dummy x)
      (prior v x) (peer v x) stop (paths v x) (pick v x) (trials x)))
    {δ η ε : ℝ≥0∞} (hide : Claims.Hm96Hiding deployedLeaf.My deployedLeaf.cs δ)
    (large : 25 ≤ least) (small : least ≤ 35) (blocks : ∀ x, blockLog C (statement x) + 3 ≤ least)
    (miss : ∀ v x a, Relation D RowOp.eval commit (statement x).toCircuitStatement a →
      ∀ t, (PMF.uniformOfFintype (Window F128 (constraints C (statement x) least)
        (maskSlot C (statement x)) 1536)).toOuterMeasure {r |
          let bs := sentValues verifier (connect prover verifier
            (maskedBits C (statement x) least a r) (peer v x t)).1
          ¬ bs <+: maskedChallengeTape _ (paths v x t (pick v x t bs)).1} ≤ η)
    (bound : ∀ x, (1 - (Fintype.card (Index x) : ℝ≥0∞)⁻¹)^(trials x) +
      (η + Fintype.card (Index x) * max (prefixError C (statement x) least δ) (logError δ)) ≤ ε) :
    Simulated (fun v x => maskedExecution C (statement x) least (prior v x) (peer v x))
      (fun x => Relation D RowOp.eval commit (statement x).toCircuitStatement) efficient (StatClose ε) := by
  intro v
  refine ⟨_,cost v,?_⟩
  intro x a rel
  exact (adaptive_simulation C (statement x) least hide large small (blocks x) (dummy x)
    (prior v x) (peer v x) stop (paths v x) (pick v x) (trials x) a rel (miss v x a rel)).mono (bound x)

/-- One prediction and one trial recover the fixed-challenge bound.
The verifier may still decide whether to continue after every bit. -/
theorem masked_interruptions_simulation {δ η : ℝ≥0∞}
    (hide : Claims.Hm96Hiding deployedLeaf.My deployedLeaf.cs δ)
    (large : 25 ≤ least) (small : least ≤ 35) (blocks : blockLog C s + 3 ≤ least)
    (dummy : Witness) (prior : PMF T) (q : T → Endpoint Party Bool A) (stop : A) (c : T → Draw)
    (a : Witness) (rel : Relation D RowOp.eval commit s.toCircuitStatement a)
    (miss : ∀ t, (PMF.uniformOfFintype (Tape)).toOuterMeasure {r | ¬ sentValues verifier
      (connect prover verifier (maskedBits C s least a r) (q t)).1 <+:
        maskedChallengeTape (shape) (c t).1} ≤ η) :
    StatClose (η + max (prefixError C s least δ) (logError δ))
      (maskedExecution C s least prior q a)
      (maskedSimulator C s least dummy prior q stop (fun t (_ : Unit) => c t) (fun _ _ => ()) 1) := by
  simpa using adaptive_simulation C s least hide large small blocks dummy prior q stop
    (fun t (_ : Unit) => c t) (fun _ _ => ()) 1 a rel miss

/-- Decode a full-width guess with the same reader as the live prover. -/
def maskedPath (S : Constraints) (bits : Bits (maskedChallengeBits S)) : FitCoins (E := F128) S :=
  ⟨(readMaskedPrefix S (List.ofFn bits)).getD (zeroMaskedCoins S), by
    rw [readMaskedPrefix_eq S _ (List.length_ofFn (f := bits)).le,Option.getD_some]
    exact fit_maskedSession (maskedChallengeTape_complete S _ (List.length_ofFn (f := bits))).1⟩

theorem maskedPath_tape (S : Constraints) (bits : Bits (maskedChallengeBits S)) :
    maskedChallengeTape S (maskedPath S bits).1 = List.ofFn bits := by
  simp only [maskedPath,readMaskedPrefix_eq S _ (List.length_ofFn (f := bits)).le,Option.getD_some]
  exact (maskedChallengeTape_complete S _ (List.length_ofFn (f := bits))).2.1

theorem maskedPath_extends (S : Constraints) (bs : Message) (bound : bs.length ≤ maskedChallengeBits S) :
    bs <+: maskedChallengeTape S (maskedPath S (fun i => bs[i.val]?.getD false)).1 := by
  rw [maskedPath_tape]
  apply List.prefix_iff_getElem?.mpr
  intro i hi
  simp [hi,hi.trans_le bound]

/-- Every adaptive bit verifier is covered by all 2^m tapes. Unread bits
are set to zero. This worst-case bound can be vacuous for a long request. -/
theorem all_paths_simulation {δ : ℝ≥0∞}
    (hide : Claims.Hm96Hiding deployedLeaf.My deployedLeaf.cs δ)
    (large : 25 ≤ least) (small : least ≤ 35) (blocks : blockLog C s + 3 ≤ least)
    (dummy : Witness) (prior : PMF T) (q : T → Endpoint Party Bool A) (stop : A)
    (n : Nat) (a : Witness) (rel : Relation D RowOp.eval commit s.toCircuitStatement a) :
    let K := (2 : ℝ≥0∞) ^ maskedChallengeBits (shape)
    StatClose ((1 - K⁻¹)^n + K * max (prefixError C s least δ) (logError δ))
      (maskedExecution C s least prior q a)
      (maskedSimulator C s least dummy prior q stop (fun _ => maskedPath (shape))
        (fun _ bs i => bs[i.val]?.getD false) n) := by
  let m := maskedChallengeBits (shape)
  have count : (Fintype.card (Bits m) : ℝ≥0∞) = 2 ^ m := by
    simp [Bits]
  dsimp only
  rw [← count]
  rw [← zero_add ((Fintype.card (Bits m) : ℝ≥0∞) * max (prefixError C s least δ) (logError δ))]
  apply adaptive_simulation C s least hide large small blocks dummy prior q stop _ _ n a rel
  intro t
  suffices ∀ r, let bs := sentValues verifier (connect prover verifier (maskedBits C s least a r) (q t)).1
                bs <+: maskedChallengeTape (shape) (maskedPath (shape) (fun i => bs[i.val]?.getD false)).1 by
    simp only [this,not_true,Set.ofPred_false]
    simp
  exact fun r => maskedPath_extends _ _ (masked_challenge_bound C s least a r (q t))

end Constructions.FlockTyped.Deployed
