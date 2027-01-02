module

public import Proofs.Constructions.FlockTyped.LearnChallenges

/-! One execution with extractable challenge commitments. Simulation may
sample private setup data together with the public verifier state. Only the
state is disclosed. Ordinary binding by itself gives no such sampler. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Verity.Security Rounds Rounds.Execution Common Endpoint
open _root_.Flock (F128)
open scoped ENNReal
variable {D : CircuitDescription RowOp} {blindBits width : ℕ}
  {commit : Commitment (Bits blindBits) width} (C : CommitmentCircuit commit)
  (s : DecidedStatement D commit) (least : Nat) {A T K M : Type}

local notation "shape" => constraints C s least
local notation "Witness" => Opening D (Blind := Bits blindBits)
local notation "Tape" => Window F128 shape (maskSlot C s) 1536
local notation "Randomness" => SimWindow F128 shape (maskSlot C s) 1536
local notation "request" => Network.maskedRequest numberCodec 128 (shape) (zeroMaskedCoins (shape))

variable (size : Nat) (receipt : T → Nat → M) (check : Nat → M → Bool → List Bool → Bool)

/-- Sample the verifier state with a private key. Read the committed bits
once and run the ordinary challenge checks against the original verifier.
The simulator neither resets the verifier nor tests for successful completion. -/
noncomputable def straightLineSimulator (dummy : Witness) (init : PMF (T × K))
    (extract : K → Nat → M → Bool) (q : T → Endpoint Party Bool A) :=
  init.bind fun z =>
    let c := maskedPath (shape) (fun i => extract z.2 i (receipt z.1 i))
    (PMF.uniformOfFintype (Randomness)).map fun u =>
      (z.1,interruptions verifier (peers verifier_ne_prover.symm
        (checkChallenges verifier size (fun i => check i (receipt z.1 i))
          (simulatedBits C s least dummy c u)) (q z.1)))

/-- For a fixed state, it suffices to predict every bit that can be
validly opened. The other positions may be filled arbitrarily. -/
theorem checked_prediction {δ : ℝ≥0∞}
    (hide : Claims.Hm96Hiding deployedLeaf.My deployedLeaf.cs δ)
    (large : 25 ≤ least) (small : least ≤ 35) (blocks : blockLog C s + 3 ≤ least)
    (dummy : Witness) (q : T → Endpoint Party Bool A) (t : T)
    (bits : Bits (maskedChallengeBits (shape)))
    (predict : ∀ i : Fin (maskedChallengeBits (shape)), ∀ b w,
      check i (receipt t i) b w = true → b = bits i)
    (a : Witness) (rel : Relation D RowOp.eval commit s.toCircuitStatement a) :
    let valid := fun i => check i (receipt t i)
    let c := maskedPath (shape) bits
    StatClose (max (prefixError C s least δ) (logError δ))
      ((PMF.uniformOfFintype (Tape)).map fun r =>
        (t,interruptions verifier (peers verifier_ne_prover.symm
          (checkChallenges verifier size valid (maskedBits C s least a r)) (q t))))
      ((PMF.uniformOfFintype (Randomness)).map fun u =>
        (t,interruptions verifier (peers verifier_ne_prover.symm
          (checkChallenges verifier size valid (simulatedBits C s least dummy c u)) (q t)))) := by
  intro valid c
  let read := checkChallenges.readRequest verifier size
  let offers := groupOffers prover verifier read (q t) verifier read
  let peer := checkedOffers [] valid offers 0
  let observe := fun log => replayView prover verifier (frameLog prover verifier size valid) q (t,log)
  let replay := fun log : List (Party × Message) => observe
    (connect prover verifier (answerTo verifier
      (fun i _ => (sentValues prover log)[i]?) (request) 0 []) peer).1
  have h := (session_simulation C s least hide
    ((covered_iff C s least).mpr ⟨large,small,blocks⟩) dummy c a rel).map replay
  have same (r : Tape) := masked_bit_log C s least a r peer c (by
    rw [show c = maskedPath (shape) bits from rfl,maskedPath_tape]
    exact checkedOffers_prefix prover verifier [] valid verifier_ne_prover.symm
      _ offers bits predict (masked_challenge_bound C s least a r peer))
  unfold realLog at h
  simp only [PMF.map_comp,Function.comp_def,replay,← same,← simulatedBits_eq C s least dummy c] at h
  have view {R : Type} (p : Endpoint Party Bool R) :
      observe (connect prover verifier p peer).1 =
        (t,interruptions verifier (peers verifier_ne_prover.symm
          (checkChallenges verifier size valid p) (q t))) :=
    checked_view size valid p q t
  simp only [view] at h
  exact h

/-- The real prior includes the public setup and the verifier's auxiliary
state. The simulated prior may retain a private extraction key. Bad keys
are charged once, regardless of how many challenge slots can be opened. -/
theorem straightLine_simulation {δ γ : ℝ≥0∞}
    (hide : Claims.Hm96Hiding deployedLeaf.My deployedLeaf.cs δ)
    (large : 25 ≤ least) (small : least ≤ 35) (blocks : blockLog C s + 3 ≤ least)
    (dummy : Witness) (prior : PMF T) (q : T → Endpoint Party Bool A)
    (init : PMF (T × K)) (extract : K → Nat → M → Bool)
    (setup : StatClose γ prior (init.map Prod.fst)) (bad : Set (T × K))
    (correct : ∀ z, z ∉ bad → ∀ i : Fin (maskedChallengeBits (shape)), ∀ b w,
      check i (receipt z.1 i) b w = true → b = extract z.2 i (receipt z.1 i)) :
    ∀ a, Relation D RowOp.eval commit s.toCircuitStatement a →
      StatClose (γ + (max (prefixError C s least δ) (logError δ) + init.toOuterMeasure bad))
        (checkedExecution C s least size receipt check prior q a)
        (straightLineSimulator C s least size receipt check dummy init extract q) := by
  intro a rel
  unfold checkedExecution straightLineSimulator
  refine (setup.bind _).trans ?_
  rw [PMF.bind_map]
  apply StatClose.bind_except init bad
  intro z hz
  exact checked_prediction C s least size receipt check hide large small blocks dummy q z.1
    (fun i => extract z.2 i (receipt z.1 i)) (correct z hz) a rel

section
variable {Pub : Type}
  (honest : PMF Pub) (keys : PMF K) (publish : K → Pub)
  (verify : Nat → (Pub × M) → Bool → Message → Bool)
  (decode : K → Nat → M → Bool)
  (first : Pub → Endpoint Party Bool (Option (Nat → M)))
  (state : Pub → PMF T) (auditor : Pub × T → Endpoint Party Bool A)

local notation "View" => (Pub × T) × Interruptions Party Bool A

/-- The setup distinguisher runs the complete exchange with the public
parameter, including the auditor's choice of commitment bits. -/
noncomputable def setupTest (a : Witness) (test : View → PMF Bool) (pk : Pub) :=
  (postedExecution C s least (first pk) size (fun i m => verify i (pk,m))
    ((state pk).map (Prod.mk pk)) auditor a).bind test

/-- Run the same receipt reader as the honest prover. Only its continuation
uses the private key. A rejected header never starts a simulated session. -/
noncomputable def dualModeSimulator (dummy : Witness) :=
  keys.bind fun k =>
    let pk := publish k
    ((state pk).map (Prod.mk pk)).bind fun t =>
      (PMF.uniformOfFintype (Randomness)).map fun u =>
        (t,interruptions verifier (peers verifier_ne_prover.symm
          (checkCommittedChallenges verifier (first pk) size (fun i m => verify i (pk,m)) fun f =>
            simulatedBits C s least dummy (maskedPath (shape) fun i => decode k i (f i)) u)
          (auditor t)))

/-- Real parameters may give perfect hiding while simulated ones allow
extraction. The setup comparison is only for the specified randomized
test. Statistical closeness of public parameters is unnecessary. -/
theorem dualMode_simulation {δ γ : ℝ≥0∞}
    (hide : Claims.Hm96Hiding deployedLeaf.My deployedLeaf.cs δ)
    (large : 25 ≤ least) (small : least ≤ 35) (blocks : blockLog C s + 3 ≤ least)
    (dummy : Witness)
    (correct : ∀ k i m b w, verify i (publish k,m) b w = true → b = decode k i m)
    (a : Witness) (rel : Relation D RowOp.eval commit s.toCircuitStatement a)
    (test : View → PMF Bool)
    (setup : let distinguish := setupTest C s least size verify first state auditor a test
             StatClose γ (honest.bind distinguish) ((keys.map publish).bind distinguish)) :
    let run := fun pk => postedExecution C s least (first pk) size (fun i m => verify i (pk,m))
      ((state pk).map (Prod.mk pk)) auditor a
    StatClose (γ + max (prefixError C s least δ) (logError δ))
      ((honest.bind run).bind test)
      ((dualModeSimulator C s least size keys publish verify decode first state auditor dummy).bind test) := by
  intro run
  change StatClose γ (honest.bind fun pk => (run pk).bind test)
    ((keys.map publish).bind fun pk => (run pk).bind test) at setup
  rw [← PMF.bind_bind,← PMF.bind_bind] at setup
  refine setup.trans (StatClose.bind ?_ test)
  unfold run dualModeSimulator
  rw [PMF.bind_map]
  apply StatClose.bind_right
  intro k
  dsimp only [Function.comp_def,postedExecution]
  apply StatClose.bind_right
  intro t
  let pk := publish k
  let valid := fun i m => verify i (pk,m)
  let after := fun x => (runAgainst prover verifier (first pk) (auditor x)).getD (none,auditor x)
  let receipt := fun x i => (after x).1.map fun f => f i
  let check := fun i (m : Option M) b w => m.any fun z => valid i z b w
  let bits := fun r : Option (Nat → M) => fun i : Fin (maskedChallengeBits (shape)) =>
    r.elim false fun f => decode k i (f i)
  have predict (i : Fin (maskedChallengeBits (shape))) (b w) :
      check i (receipt t i) b w = true → b = bits (after t).1 i := by
    unfold receipt bits
    cases (after t).1 with
    | none => simp [check]
    | some f => exact correct k i (f i) b w
  let observe := replayView prover verifier (prependLog prover verifier (first pk)) auditor
  have h := (checked_prediction C s least size receipt check hide large small blocks
    dummy (fun x => (after x).2) t (bits (after t).1) predict a rel).map observe
  have real (r : Tape) := posted_view (first pk) size valid auditor t (fun _ => maskedBits C s least a r)
  have simulated (u : Randomness) := posted_view (first pk) size valid auditor t
    (fun r => simulatedBits C s least dummy (maskedPath (shape) (bits r)) u)
  rw [PMF.map_comp,PMF.map_comp] at h
  dsimp only [Function.comp_def,observe,check,receipt,after] at h
  dsimp only at real simulated
  simp only [real,simulated] at h
  exact h

/-- One simulator per verifier, fixed before the witness and test.
The setup comparison is a primitive assumption. Its use here requires
a budget for the specific reduction, separate from simulator efficiency. -/
theorem dualMode_private {Auditor : Type} {δ γ : ℝ≥0∞}
    (hide : Claims.Hm96Hiding deployedLeaf.My deployedLeaf.cs δ)
    (large : 25 ≤ least) (small : least ≤ 35) (blocks : blockLog C s + 3 ≤ least)
    (dummy : Witness)
    (correct : ∀ k i m b w, verify i (publish k,m) b w = true → b = decode k i m)
    (states : Auditor → Pub → PMF T)
    (peers : Auditor → Pub × T → Endpoint Party Bool A)
    (efficient : PMF View → Prop) (allowed : (View → PMF Bool) → Prop)
    (cost : ∀ v, efficient (dualModeSimulator C s least size keys publish verify decode first
      (states v) (peers v) dummy))
    (feasible : (Pub → PMF Bool) → Prop)
    (reduction : ∀ v a, Relation D RowOp.eval commit s.toCircuitStatement a →
      ∀ test, allowed test → feasible (setupTest C s least size verify first
        (states v) (peers v) a test))
    (indist : ∀ distinguish, feasible distinguish →
      StatClose γ (honest.bind distinguish) ((keys.map publish).bind distinguish)) :
    Private (fun v a => honest.bind fun pk => postedExecution C s least (first pk) size
      (fun i m => verify i (pk,m)) ((states v pk).map (Prod.mk pk)) (peers v) a)
      (Relation D RowOp.eval commit s.toCircuitStatement) efficient
      (fun p r => ∀ test, allowed test →
        StatClose (γ + max (prefixError C s least δ) (logError δ)) (p.bind test) (r.bind test)) := by
  intro v
  refine ⟨_,cost v,?_⟩
  intro a rel test h
  exact dualMode_simulation C s least size honest keys publish verify decode first
    (states v) (peers v) hide large small blocks dummy correct a rel test
    (indist _ (reduction v a rel test h))

end

end Constructions.FlockTyped.Deployed
