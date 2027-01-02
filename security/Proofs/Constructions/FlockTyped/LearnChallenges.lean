module
public import Proofs.Constructions.EndpointCommitment
public import Proofs.Constructions.FlockTyped.AdaptivePrivacy
public import Proofs.Constructions.EndpointWire

/-! Predict the verifier’s next challenges from independent executions
with public dummy data. The verifier can stop after any delivered bit. -/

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
local notation "request" => Network.maskedRequest numberCodec 128 (shape) (zeroMaskedCoins (shape))
local notation "setup" => (constraints C · least)

/-- The verifier's delivered challenges against this particular prover tape. -/
def maskedChallenges (a : Witness) (q : Endpoint Party Bool A) (r : Tape) :=
  sentValues verifier (connect prover verifier (maskedBits C s least a r) q).1

private theorem challenges_before_openings (a : Witness) (q : Endpoint Party Bool A)
    (stop : A) (r : Tape) (c : Draw) (test : Message → Bool)
    (supported : ∀ bs, test bs → bs <+: maskedChallengeTape (shape) c.1) :
    test (maskedChallenges C s least a q r) =
      test (sentValues verifier (connect prover verifier
        (answerTo verifier (fun i _ => (preReplies C s least a c r)[i]?) (request) 0 []) q).1) := by
  let tape := maskedChallengeTape (shape) c.1
  let ms := sentValues prover (sessionLog C s least a c r)
  let replay := answerTo verifier (fun i _ => ms[i]?) (request) 0 []
  let forced := supply stop q tape
  have eq : (connect prover verifier (maskedBits C s least a r) forced).1 =
      (connect prover verifier replay forced).1 :=
    masked_bit_log C s least a r forced c (sentValues_supply_prefix ..)
  have bound : (sentValues verifier (connect prover verifier replay q).1).length ≤ tape.length := by
    apply sentValues_answerTo_length prover verifier verifier_ne_prover.symm
    intro ans
    rw [masked_sends,maskedChallengeTape_length _ _ (zeroMaskedCoins_fit _)]
    exact (maskedChallengeTape_length _ _ c.2).symm
  have matchTape : test (maskedChallenges C s least a q r) =
      test (sentValues verifier (connect prover verifier replay q).1) := by
    unfold maskedChallenges
    rw [observe_supply prover verifier verifier_ne_prover.symm stop _ _ _
          ((masked_challenge_bound C s least a r q).trans_eq (maskedChallengeTape_length _ _ c.2).symm) test supported,
        observe_supply prover verifier verifier_ne_prover.symm stop _ _ _ bound test supported]
    rw [show (connect prover verifier (maskedBits C s least a r) (supply stop q tape)).1 = _
      from eq]
  rw [matchTape]
  suffices sentValues verifier (connect prover verifier replay q).1 =
      sentValues verifier (connect prover verifier
        (answerTo verifier (fun i _ => (preReplies C s least a c r)[i]?) (request) 0 []) q).1 by rw [this]
  refine sentValues_answerTo_congr prover verifier verifier_ne_prover.symm _ _ _ _ _ _
    (openingIndex (shape)) ?_ ?_
  · intro ys len ans
    let z := zeroMaskedCoins (E := F128) (shape)
    have fit : z.Fit := zeroMaskedCoins_fit _
    refine congrArg List.length (Network.twice_challenges numberCodec 128 (shape) z.points
      (Network.maskedRepetition_nonadaptive _ _ _ z.first)
      (Network.maskedRepetition_nonadaptive _ _ _ z.second) ys ?_ ans)
    rw [len,openingIndex,(maskedRepetition_read (shape) _ fit.1).inputCount [],
      (maskedRepetition_read (shape) _ fit.2).inputCount [],maskedRepetitionCount]
    omega
  intro j hj bs
  rw [Nat.zero_add] at hj
  rw [preReplies_log,List.getElem?_take,ite_eq_left hj]

/-- Any test supported on prefixes of one tape is determined before
the openings. This covers both agreement and exact stopping points. -/
theorem challenge_agreement_close {δ : ℝ≥0∞}
    (hide : Claims.Hm96Hiding deployedLeaf.My deployedLeaf.cs δ)
    (cov : Covered D commit setup (maskSlot C) s) (a dummy : Witness) (q : Endpoint Party Bool A)
    (stop : A) (c : Draw) (test : Message → Bool)
    (supported : ∀ bs, test bs → bs <+: maskedChallengeTape (shape) c.1) :
    StatClose (prefixError C s least δ)
      ((PMF.uniformOfFintype (Tape)).map fun r => test (maskedChallenges C s least a q r))
      ((PMF.uniformOfFintype (Tape)).map fun r => test (maskedChallenges C s least dummy q r)) := by
  let observe := fun ms : List Message =>
    test (sentValues verifier (connect prover verifier
      (answerTo verifier (fun i _ => ms[i]?) (request) 0 []) q).1)
  have h := (fixed_preReplies C s least hide cov a dummy c).map observe
  simp only [PMF.map_comp,Function.comp_def,observe,
    ← challenges_before_openings C s least a q stop _ c test supported,
    ← challenges_before_openings C s least dummy q stop _ c test supported] at h
  exact h

/-- Simulate on any completion of bs. Keep exactly the logs in which
the verifier delivered bs, including termination inside a field. -/
noncomputable def prefixTrial (dummy : Witness) (q : Endpoint Party Bool A) (stop : A)
    (bs : Message) :=
  let path := maskedPath (shape) (fun i => bs[i.val]?.getD false)
  (simulatedBitLog C s least dummy q stop path).map (selectLog prover verifier q id bs)

/-- Charge a stopping length of mass d to one prefix bs. The allowance
β covers other prefixes of that length in the dummy run. No assumption
on the likelihood of reaching the last challenge is needed. -/
theorem prefixTrial_upper {δ d β : ℝ≥0∞}
    (hide : Claims.Hm96Hiding deployedLeaf.My deployedLeaf.cs δ)
    (large : 25 ≤ least) (small : least ≤ 35) (blocks : blockLog C s + 3 ≤ least)
    (dummy : Witness) (q : Endpoint Party Bool A) (stop : A)
    (a : Witness) (rel : Relation D RowOp.eval commit s.toCircuitStatement a)
    (bs : Message) (bound : bs.length ≤ maskedChallengeBits (shape)) (hd : d ≤ 1)
    (gap : d ≤ (PMF.uniformOfFintype (Tape)).toOuterMeasure
      {r | bs = maskedChallenges C s least dummy q r} + β)
    (k : Nat) (E : Set (List (Party × Bool))) :
    let ε := max (prefixError C s least δ) (logError δ)
    d * (retry (Race.draw (prefixTrial C s least dummy q stop bs) d) [] k).toOuterMeasure E ≤
      d * (2⁻¹ : ℝ≥0∞)^k + ((PMF.uniformOfFintype (Tape)).toOuterMeasure
        {r | bs = maskedChallenges C s least a q r ∧
          (connect prover verifier (maskedBits C s least a r) q).1 ∈ E} +
        ε + (ε + prefixError C s least δ + β)) := by
  intro ε
  let path := maskedPath (shape) (fun i => bs[i.val]?.getD false)
  have pre := maskedPath_extends (shape) bs bound
  let live := fun r => (connect prover verifier (maskedBits C s least a r) q).1
  have keep (r : Tape) :
      selectLog prover verifier q id bs
        (connect prover verifier (maskedBits C s least a r)
          (supply stop q (maskedChallengeTape (shape) path.1))).1 =
        if bs = maskedChallenges C s least a q r then some (live r) else none :=
    select_prefix prover verifier verifier_ne_prover.symm stop _ _ _ bs
      ((masked_challenge_bound C s least a r q).trans_eq
        (maskedChallengeTape_length _ _ path.2).symm) pre
  have close := (simulatedBitLog_close C s least hide large small blocks dummy q stop path a rel).map
    (selectLog prover verifier q id bs)
  simp only [PMF.map_comp,Function.comp_def,keep] at close
  have events (F : Set (List (Party × Bool))) := close (some '' F)
  have eq (F : Set (List (Party × Bool))) :
      (fun r => if bs = maskedChallenges C s least a q r then some (live r) else none) ⁻¹'
        (some '' F) = {r | bs = maskedChallenges C s least a q r ∧ live r ∈ F} := by
    ext r
    by_cases h : bs = maskedChallenges C s least a q r <;> simp [h]
  apply Race.upper _ hd
  · have h := (events E).2
    conv at h => rhs; lhs; rw [PMF.toOuterMeasure_map_apply,eq]
    exact h
  · have h := (events Set.univ).1
    rw [PMF.toOuterMeasure_map_apply,eq] at h
    simp only [Set.mem_univ,and_true] at h
    have transfer := (challenge_agreement_close C s least hide
      ((covered_iff C s least).mpr ⟨large,small,blocks⟩) a dummy q stop path
      (fun ys => decide (bs = ys)) (fun ys ok => by rwa [← of_decide_eq_true ok])) {true}
    have fromDummy := transfer.2
    simp only [PMF.toOuterMeasure_map_apply,Set.preimage,
      Set.mem_singleton_iff,decide_eq_true_eq] at fromDummy
    have result := gap.trans (add_le_add (fromDummy.trans (add_le_add h le_rfl)) le_rfl)
    simp only [add_assoc] at result ⊢
    exact result

/-- Run the verifier n times from its original state against fresh dummy
provers. Simulate once on a completion of the longest observed prefix.
No challenge vector or method for reading a commitment is an input. -/
noncomputable def probeSimulator (dummy : Witness) (prior : PMF T)
    (q : T → Endpoint Party Bool A) (stop : A) (n : Nat) :=
  prior.bind fun t =>
    (learnLog (maskedChallenges C s least dummy (q t)) n (fun bs =>
      simulatedBitLog C s least dummy (q t) stop (maskedPath (shape) (fun i => bs[i.val]?.getD false)))).map
        fun log => replayView prover verifier (fun _ l => l) q (t,log)

/-- The public chance that one more dummy run disagrees with the
prediction obtained from n preceding runs, starting in the same state. -/
noncomputable def probeMiss (dummy : Witness) (q : Endpoint Party Bool A) (n : Nat) : ℝ≥0∞ :=
  let probe := maskedChallenges C s least dummy q
  (PMF.uniformOfFintype ((Fin n → Tape) × Tape)).toOuterMeasure
    {z | ¬ probe z.2 <+: maskedChallengeTape (shape)
      (maskedPath (shape) (fun i => (longestPrefix (probe ∘ z.1))[i.val]?.getD false)).1}

/-- Arbitrary adaptive verifier. The prediction error is measured
entirely on public data. No condition on the real verifier's choice
of challenges is imposed across different witnesses. -/
theorem probe_simulation {δ η : ℝ≥0∞}
    (hide : Claims.Hm96Hiding deployedLeaf.My deployedLeaf.cs δ)
    (large : 25 ≤ least) (small : least ≤ 35) (blocks : blockLog C s + 3 ≤ least)
    (dummy : Witness) (prior : PMF T) (q : T → Endpoint Party Bool A) (stop : A)
    (n : Nat) (a : Witness) (rel : Relation D RowOp.eval commit s.toCircuitStatement a)
    (miss : (∑' t, prior t * probeMiss C s least dummy (q t) n) ≤ η) :
    StatClose (η + prefixError C s least δ + max (prefixError C s least δ) (logError δ))
      (maskedExecution C s least prior q a)
      (probeSimulator C s least dummy prior q stop n) := by
  let err := fun t => probeMiss C s least dummy (q t) n + prefixError C s least δ +
    max (prefixError C s least δ) (logError δ)
  unfold maskedExecution probeSimulator
  refine StatClose.mono (StatClose.bind_mean prior err ?_) ?_
  · intro t
    apply maskedInterruptions_close C s least q t a
    let path := fun bs : Message => maskedPath (shape) (fun i => bs[i.val]?.getD false)
    let simulate := fun bs => simulatedBitLog C s least dummy (q t) stop (path bs)
    exact learnLog_close prover verifier verifier_ne_prover.symm (maskedBits C s least a)
      (q t) stop (maskedChallenges C s least dummy (q t)) n simulate
      (fun bs => maskedChallengeTape (shape) (path bs).1)
      (fun bs => challenge_agreement_close C s least hide
        ((covered_iff C s least).mpr ⟨large,small,blocks⟩) a dummy (q t) stop (path bs)
        (fun ys => decide (ys <+: maskedChallengeTape (shape) (path bs).1))
        (fun _ h => of_decide_eq_true h))
      (fun bs => simulatedBitLog_close C s least hide large small blocks dummy (q t) stop (path bs) a rel)
  · simp only [err,mul_add,ENNReal.tsum_add,ENNReal.tsum_mul_right,prior.tsum_coe,one_mul]
    exact add_le_add (add_le_add miss le_rfl) le_rfl

/-- Two independent dummy sessions begin in the same verifier state.
A shorter run is consistent if its challenges are a prefix of the longer
one. The verifier need not make the same stopping decisions. -/
noncomputable def challengeConflict (dummy : Witness) (q : Endpoint Party Bool A) : ℝ≥0∞ :=
  let probe := maskedChallenges C s least dummy q
  (PMF.uniformOfFintype (Tape × Tape)).toOuterMeasure
    {z | ¬ probe z.1 <+: probe z.2 ∧ ¬ probe z.2 <+: probe z.1}

def deliveredCount (a : Witness) (q : Endpoint Party Bool A) (r : Tape) :
    Fin (maskedChallengeBits (shape) + 1) :=
  ⟨(maskedChallenges C s least a q r).length,
    Nat.lt_succ_of_le (masked_challenge_bound C s least a r q)⟩

/-- Sample a dummy prefix. Race a fixed-tape simulator against fresh
dummy runs that reach exactly the sampled length. Only those runs
consume a retry. The simulator does not use the analysis threshold τ. -/
noncomputable def retryLog (dummy : Witness) (q : Endpoint Party Bool A) (stop : A) (k : Nat) :=
  let P := PMF.uniformOfFintype (Tape)
  let tag := deliveredCount C s least dummy q
  P.bind fun r =>
    retry (Race.draw (prefixTrial C s least dummy q stop (maskedChallenges C s least dummy q r))
      (P.toOuterMeasure {u | tag u = tag r})) [] k

private theorem same_length_prefix {x y : Message} (h : x.length = y.length)
    (pre : x <+: y) : x = y := by
  obtain ⟨z,rfl⟩ := pre
  simp at h
  simp [h]

/-- Statistical simulation for one arbitrary verifier state. The only
challenge-dependent error is an incompatible pair of public dummy runs. -/
theorem retryLog_close {δ τ : ℝ≥0∞}
    (hide : Claims.Hm96Hiding deployedLeaf.My deployedLeaf.cs δ)
    (large : 25 ≤ least) (small : least ≤ 35) (blocks : blockLog C s + 3 ≤ least)
    (dummy : Witness) (q : Endpoint Party Bool A) (stop : A)
    (a : Witness) (rel : Relation D RowOp.eval commit s.toCircuitStatement a)
    (k : Nat) (pos : τ ≠ 0) (fin : τ ≠ ⊤) :
    let α := prefixError C s least δ
    let ε := max α (logError δ)
    StatClose ((2⁻¹ : ℝ≥0∞)^k + ↑(maskedChallengeBits (shape) + 1) * (ε + ε + α + τ) +
        challengeConflict C s least dummy q / τ)
      ((PMF.uniformOfFintype (Tape)).map fun r =>
        (connect prover verifier (maskedBits C s least a r) q).1)
      (retryLog C s least dummy q stop k) := by
  intro α ε
  let tag := deliveredCount C s least dummy q
  let probe := maskedChallenges C s least dummy q
  let bad : Set (Tape × Tape) := {z | ¬ probe z.1 <+: probe z.2 ∧ ¬ probe z.2 <+: probe z.1}
  rw [← Fintype.card_fin (maskedChallengeBits (shape) + 1)]
  unfold retryLog challengeConflict
  apply Race.aggregate tag (deliveredCount C s least a q) _ _ bad pos fin
  intro r E
  let P := PMF.uniformOfFintype (Tape)
  have gap : P.toOuterMeasure {u | tag u = tag r} ≤
      P.toOuterMeasure {u | probe r = probe u} + P.toOuterMeasure {u | (r,u) ∈ bad} := by
    refine le_trans ?_ (MeasureTheory.measure_union_le (μ := P.toOuterMeasure) _ _)
    apply MeasureTheory.OuterMeasure.mono
    intro u eq
    have len : (probe u).length = (probe r).length := congrArg Fin.val (show tag u = tag r from eq)
    by_cases same : probe r = probe u
    · exact Or.inl same
    exact Or.inr ⟨fun h => same (same_length_prefix len.symm h),
      fun h => same (same_length_prefix len h).symm⟩
  refine (prefixTrial_upper C s least hide large small blocks dummy q stop a rel (probe r)
    (masked_challenge_bound C s least dummy r q) (toOuterMeasure_le_one _ _) gap k E).trans ?_
  simp only [add_assoc]
  refine add_le_add le_rfl (add_le_add ?_ le_rfl)
  apply MeasureTheory.OuterMeasure.mono
  intro u hu
  exact ⟨Fin.ext (congrArg List.length hu.1.symm),hu.2⟩

/-- A verifier committed before either run can disagree only by supplying
two valid openings of the same slot. The probability is for this particular
pair of reset runs. A computational binding theorem must cover their cost. -/
theorem challengeConflict_le {M W : Type} (dummy : Witness) (q : Endpoint Party Bool A)
    (receipt : Nat → M) (check : Nat → M → Bool → W → Prop) (cert : Tape → Nat → W)
    (valid : ∀ r i (h : i < (maskedChallenges C s least dummy q r).length),
      check i (receipt i) (maskedChallenges C s least dummy q r)[i] (cert r i)) :
    let probe := maskedChallenges C s least dummy q
    challengeConflict C s least dummy q ≤
      (PMF.uniformOfFintype (Tape × Tape)).toOuterMeasure {z |
        ∃ i u v, openingPair (probe z.1) (probe z.2) (cert z.1) (cert z.2) = some (i,u,v) ∧
          u.1 ≠ v.1 ∧ check i (receipt i) u.1 u.2 ∧ check i (receipt i) v.1 v.2} := by
  intro probe
  apply MeasureTheory.OuterMeasure.mono
  exact fun z => openingPair_valid (fun i => check i (receipt i))
    (probe z.1) (probe z.2) _ _ (valid z.1) (valid z.2)

section
variable {W M : Type} (pad : W) (receipt : Nat → M) (check : Nat → M → Bool → W → Bool)

def probeCertificate (dummy : Witness) (q : Endpoint Party (Bool × W) A)
    (r : Tape) (i : Nat) : W :=
  let peer := checkedOffers pad (fun j => check j (receipt j)) q 0
  let log := (connect prover verifier (maskedBits C s least dummy r) peer).1
  ((sentValues verifier (certifiedLog prover verifier pad q log))[i]?.map Prod.snd).getD pad

/-- Two reset runs on dummy inputs. The event requires actual certificates
for different bits at the same slot of the same receipt. It is this
experiment, including certificate recovery, that binding must cover. -/
noncomputable def openingSample (dummy : Witness) (q : Endpoint Party (Bool × W) A) :=
  let peer := checkedOffers pad (fun i => check i (receipt i)) q 0
  let probe := maskedChallenges C s least dummy peer
  let cert := probeCertificate C s least pad receipt check dummy q
  (PMF.uniformOfFintype (Tape × Tape)).map fun z =>
    (openingPair (probe z.1) (probe z.2) (cert z.1) (cert z.2)).map fun (i,u,v) =>
      (i,receipt i,u,v)

noncomputable def openingRisk (dummy : Witness) (q : Endpoint Party (Bool × W) A) :=
  (openingSample C s least pad receipt check dummy q).toOuterMeasure
    (Verity.Commitment.equivocation check)

/-- Perfect binding is one sufficient condition for zero risk. It is
incompatible with perfect hiding for correctly opened bits. -/
theorem openingRisk_zero (dummy : Witness) (q : Endpoint Party (Bool × W) A)
    (binding : ∀ i, Verity.Commitment.Binding (fun m b => ∃ w, check i m b w = true)) :
    openingRisk C s least pad receipt check dummy q = 0 := by
  unfold openingRisk openingSample
  rw [Verity.Commitment.equivocation_map]
  apply le_antisymm _ bot_le
  change _ ≤ (0 : ℝ≥0∞)
  rw [← MeasureTheory.OuterMeasure.empty (PMF.uniformOfFintype (Tape × Tape)).toOuterMeasure]
  apply MeasureTheory.OuterMeasure.mono
  rintro z ⟨i,u,v,_,ne,hu,hv⟩
  exact (ne (binding i (receipt i) u.1 v.1 ⟨_,hu⟩ ⟨_,hv⟩)).elim

theorem checked_conflict_le (dummy : Witness) (q : Endpoint Party (Bool × W) A) :
    challengeConflict C s least dummy (checkedOffers pad (fun i => check i (receipt i)) q 0) ≤
      openingRisk C s least pad receipt check dummy q := by
  unfold openingRisk openingSample
  rw [Verity.Commitment.equivocation_map]
  refine challengeConflict_le C s least dummy (checkedOffers pad (fun i => check i (receipt i)) q 0)
    receipt (fun i m b w => check i m b w = true)
    (probeCertificate C s least pad receipt check dummy q) ?_
  intro r i hi
  have hv := checkedOffers_valid prover verifier pad (fun j => check j (receipt j))
    verifier_ne_prover.symm (maskedBits C s least dummy r) q 0 i hi
  rw [Nat.zero_add] at hv
  exact hv

end

/-- A prediction can fail only at a strict length record or a conflict
with a probe. The probability bound involves just two dummy runs. -/
theorem probeMiss_le (dummy : Witness) (q : Endpoint Party Bool A) (n : Nat) :
    probeMiss C s least dummy q n ≤
      recordRisk n (fun r => (maskedChallenges C s least dummy q r).length) +
      n * challengeConflict C s least dummy q :=
  longestPrefix_miss (maskedChallenges C s least dummy q) n
    (fun bs => maskedChallengeTape (shape) (maskedPath (shape) (fun i => bs[i.val]?.getD false)).1)
    (fun r => maskedPath_extends _ _ (masked_challenge_bound C s least dummy r q))

section
variable {M : Type} (size : Nat) (receipt : T → Nat → M)
  (check : Nat → M → Bool → List Bool → Bool)

/-- Framing and replay recover all interruptions of one live exchange.
This identity is independent of the prover and the sampler. -/
theorem checked_view {R : Type} (valid : Nat → Bool → List Bool → Bool)
    (p : Endpoint Party Bool R) (q : T → Endpoint Party Bool A) (t : T) :
    let read := checkChallenges.readRequest verifier size
    let peer := checkedOffers [] valid (groupOffers prover verifier read (q t) verifier read) 0
    let log := (connect prover verifier p peer).1
    replayView prover verifier (frameLog prover verifier size valid) q (t,log) =
      (t,interruptions verifier (peers verifier_ne_prover.symm
        (checkChallenges verifier size valid p) (q t))) :=
  replayView_of_log prover verifier
    (peers_idle verifier_ne_prover.symm (checkChallenges verifier size valid p) (q t))
    (frameLog prover verifier size valid) q t _ rfl
    (checkChallenges_log prover verifier verifier_ne_prover.symm size valid p (q t)).symm

/-- The actual verifier view, including its initial state and every
interruption during receipt checking. -/
noncomputable def checkedExecution (prior : PMF T) (q : T → Endpoint Party Bool A) (a : Witness) :=
  prior.bind fun t => (PMF.uniformOfFintype (Tape)).map fun r =>
    (t,interruptions verifier (peers verifier_ne_prover.symm
      (checkChallenges verifier size (fun i => check i (receipt t i))
        (maskedBits C s least a r)) (q t)))

end

section
variable {M : Type} (first : Endpoint Party Bool (Option (Nat → M))) (size : Nat)
    (check : Nat → M → Bool → List Bool → Bool) (prior : PMF T) (q : T → Endpoint Party Bool A)

/-- Run the public commitment exchange before releasing any prover bit.
For a fixed-width header take `first = receiveFixed verifier decode width`.
A failed decode stops immediately. -/
noncomputable def postedExecution (a : Witness) :=
  prior.bind fun t => (PMF.uniformOfFintype (Tape)).map fun r =>
    (t, interruptions verifier (peers verifier_ne_prover.symm
      (checkCommittedChallenges verifier first size check (fun _ => maskedBits C s least a r)) (q t)))

/-- A public prefix followed by checked challenges. Once the prefix
succeeds the peer's residual endpoint determines the rest of the exchange.
On rejection or a stop the prefix alone determines every observation. -/
theorem posted_view {R : Type} (t : T) (p : Option (Nat → M) → Endpoint Party Bool R) :
    let after := (runAgainst prover verifier first (q t)).getD (none,q t)
    let valid := fun i b w => (after.1.map (fun f => f i)).any fun m => check i m b w
    let observe := replayView prover verifier (prependLog prover verifier first) q
    observe (t,interruptions verifier (peers verifier_ne_prover.symm
      (checkChallenges verifier size valid (p after.1)) after.2)) =
      (t,interruptions verifier (peers verifier_ne_prover.symm
        (checkCommittedChallenges verifier first size check (fun f => p (some f))) (q t))) := by
  intro after valid observe
  let cont := fun f : Nat → M => checkChallenges verifier size (fun i => check i (f i)) (p (some f))
  refine replayView_of_log prover verifier
    (peers_idle verifier_ne_prover.symm (first >>= fun result => result.elim (.done ()) cont) (q t))
    (prependLog prover verifier first) q t _ rfl ?_
  apply prependLog_eq prover verifier first (q t) cont
  intro f rest h
  simp only [after,h,Option.getD_some,valid,Option.map_some,Option.any_some]
  exact recover_prefix prover verifier (peers verifier_ne_prover.symm (cont f) rest)
    (peers_idle verifier_ne_prover.symm (cont f) rest)

end

section
variable {M : Type} (size : Nat) (receipt : T → Nat → M)
    (check : Nat → M → Bool → List Bool → Bool)

/-- Restart the verifier in the same state with two independent public
dummy runs. Output only the first conflicting opening pair, if any. -/
noncomputable def openingExperiment (dummy : Witness) (prior : PMF T) (q : T → Endpoint Party Bool A) :=
  let read := checkChallenges.readRequest verifier size
  prior.bind fun t => openingSample C s least [] (receipt t) check dummy
    (groupOffers prover verifier read (q t) verifier read)

/-- Sample the prior once. Reconstruct interruptions, including partial
openings, from a sampler for the checked log at that initial state. -/
noncomputable def replayChecked {Out : Type} (prior : PMF T) (q : T → Endpoint Party Bool A)
    (sample : Endpoint Party Bool (Option Unit) →
      (List (Party × Bool) → T × Interruptions Party Bool A) → PMF Out) : PMF Out :=
  let read := checkChallenges.readRequest verifier size
  let valid := fun t i => check i (receipt t i)
  let peer := fun t => checkedOffers [] (valid t) (groupOffers prover verifier read (q t) verifier read) 0
  prior.bind fun t => sample (peer t) fun log =>
    replayView prover verifier (frameLog prover verifier size (valid t)) q (t,log)

/-- The simulator has the verifier's initial distribution and a public
dummy opening. It never receives the real witness. -/
noncomputable def retrySimulator (dummy : Witness) (prior : PMF T) (q : T → Endpoint Party Bool A)
    (k : Nat) :=
  replayChecked size receipt check prior q fun peer view =>
    (retryLog C s least dummy peer none k).map view

end

/-- An arbitrary bit verifier can stop during an opening or request
the wrong direction. The real experiment runs the framed prover. Only
the simulation reconstructs its wire log from a checked exchange. -/
theorem checked_simulation {M : Type} (size : Nat) (receipt : T → Nat → M)
    (check : Nat → M → Bool → List Bool → Bool)
    {δ : ℝ≥0∞} (hide : Claims.Hm96Hiding deployedLeaf.My deployedLeaf.cs δ)
    (large : 25 ≤ least) (small : least ≤ 35) (blocks : blockLog C s + 3 ≤ least)
    (dummy : Witness) (prior : PMF T) (q : T → Endpoint Party Bool A)
    (n : Nat) (a : Witness) (rel : Relation D RowOp.eval commit s.toCircuitStatement a) :
    let read := checkChallenges.readRequest verifier size
    let valid := fun t i => check i (receipt t i)
    let peer := fun t => checkedOffers [] (valid t) (groupOffers prover verifier read (q t) verifier read) 0
    let observe := fun z : T × Interruptions Party Bool (Option Unit) =>
      let log := recoverView prover verifier (peer z.1) z.2
      replayView prover verifier (frameLog prover verifier size (valid z.1)) q (z.1,log)
    let risk := ∑' t, prior t *
      (recordRisk n (fun r => (maskedChallenges C s least dummy (peer t) r).length) +
        n * openingRisk C s least [] (receipt t) check dummy (groupOffers prover verifier read (q t) verifier read))
    let live := checkedExecution C s least size receipt check prior q a
    StatClose (risk + prefixError C s least δ + max (prefixError C s least δ) (logError δ))
      live
      ((probeSimulator C s least dummy prior peer none n).map observe) := by
  intro read valid peer observe risk live
  suffices real : (maskedExecution C s least prior peer a).map observe = live by
    rw [← real]
    apply StatClose.map
    apply probe_simulation C s least hide large small blocks dummy prior peer none n a rel
    apply ENNReal.tsum_le_tsum
    intro t
    apply mul_le_mul_right
    exact (probeMiss_le C s least dummy (peer t) n).trans (add_le_add le_rfl
      (mul_le_mul_right (checked_conflict_le C s least [] (receipt t) check dummy
        (groupOffers prover verifier read (q t) verifier read)) _))
  unfold maskedExecution live checkedExecution
  rw [PMF.map_bind]
  apply congrArg (PMF.bind prior)
  funext t
  rw [PMF.map_comp]
  apply congrArg (PMF.map · (PMF.uniformOfFintype (Tape)))
  funext r
  let p := maskedBits C s least a r
  have eq : recoverView prover verifier (peer t) (maskedInterruptions C s least a r (peer t)) =
      (connect prover verifier p (peer t)).1 :=
    recover_prefix prover verifier (peers verifier_ne_prover.symm p (peer t))
      (peers_idle verifier_ne_prover.symm p (peer t))
  dsimp only [Function.comp_def,observe]
  rw [eq]
  exact checked_view size (valid t) p q t

/-- Expected-time alternative to the bounded probe simulator. Sample
the verifier state once, then replay the framed transcript directly
from the simulated log. The only binding term is a two-run opening
event under that same state. The threshold is used only in the proof. -/
theorem checked_retry_simulation {M : Type} (size : Nat) (receipt : T → Nat → M)
    (check : Nat → M → Bool → List Bool → Bool)
    {δ τ : ℝ≥0∞} (hide : Claims.Hm96Hiding deployedLeaf.My deployedLeaf.cs δ)
    (large : 25 ≤ least) (small : least ≤ 35) (blocks : blockLog C s + 3 ≤ least)
    (dummy : Witness) (prior : PMF T) (q : T → Endpoint Party Bool A)
    (k : Nat) (pos : τ ≠ 0) (fin : τ ≠ ⊤)
    (a : Witness) (rel : Relation D RowOp.eval commit s.toCircuitStatement a) :
    let α := prefixError C s least δ
    let ε := max α (logError δ)
    let risk := (openingExperiment C s least size receipt check dummy prior q).toOuterMeasure
      (Verity.Commitment.equivocation check)
    StatClose ((2⁻¹ : ℝ≥0∞)^k + ↑(maskedChallengeBits (shape) + 1) * (ε + ε + α + τ) + risk / τ)
      (checkedExecution C s least size receipt check prior q a)
      (retrySimulator C s least size receipt check dummy prior q k) := by
  intro α ε risk
  let read := checkChallenges.readRequest verifier size
  let valid := fun t i => check i (receipt t i)
  let offers := fun t => groupOffers prover verifier read (q t) verifier read
  let peer := fun t => checkedOffers [] (valid t) (offers t) 0
  let observe := fun t log =>
    replayView prover verifier (frameLog prover verifier size (valid t)) q (t,log)
  unfold checkedExecution retrySimulator replayChecked
  let err := fun t => (2⁻¹ : ℝ≥0∞)^k + ↑(maskedChallengeBits (shape) + 1) * (ε + ε + α + τ) +
    challengeConflict C s least dummy (peer t) / τ
  refine StatClose.mono (StatClose.bind_mean prior err ?_) ?_
  · intro t
    have h := (retryLog_close C s least hide large small blocks dummy (peer t) none a rel k pos fin).map
      (observe t)
    rw [PMF.map_comp] at h
    refine Eq.mp (congrArg (fun dist => StatClose (err t) dist
      ((retryLog C s least dummy (peer t) none k).map (observe t))) ?_) h
    apply congrArg (PMF.map · (PMF.uniformOfFintype (Tape)))
    funext r
    let p := maskedBits C s least a r
    exact checked_view size (valid t) p q t
  · have h : (∑' t, prior t * challengeConflict C s least dummy (peer t)) ≤ risk := by
      unfold risk openingExperiment
      rw [PMF.toOuterMeasure_bind_apply]
      exact ENNReal.tsum_le_tsum fun t => mul_le_mul_right
        (checked_conflict_le C s least [] (receipt t) check dummy (offers t)) (prior t)
    simp only [err,mul_add,ENNReal.tsum_add,ENNReal.tsum_mul_right,prior.tsum_coe,one_mul]
    apply add_le_add le_rfl
    simp only [div_eq_mul_inv,← mul_assoc,ENNReal.tsum_mul_right]
    exact mul_le_mul_left h _

/-- One public simulator per auditor, uniform across all witnesses.
Binding is a statement solely about the commitment check and its budget.
The reduction budget includes two dummy sessions and certificate recovery.
The simulator budget includes replay and the expected cost of retries. -/
theorem checked_simulated {M Public Auditor : Type} (size : Nat)
    (check : Nat → M → Bool → List Bool → Bool)
    (statement : Public → DecidedStatement D commit) (dummy : Public → Witness)
    (prior : Auditor → Public → PMF T) (q : Auditor → Public → T → Endpoint Party Bool A)
    (receipt : Auditor → Public → T → Nat → M) (k : Public → Nat)
    (efficient : (Public → PMF (T × Interruptions Party Bool A)) → Prop)
    (cost : ∀ v, efficient (fun x => retrySimulator C (statement x) least size (receipt v x)
      check (dummy x) (prior v x) (q v x) (k x)))
    (feasible : (Public → PMF (Option (Nat × M × (Bool × Message) × (Bool × Message)))) → Prop)
    (reduction : ∀ v, feasible (fun x => openingExperiment C (statement x) least size (receipt v x)
      check (dummy x) (prior v x) (q v x)))
    {δ β τ η : ℝ≥0∞}
    (binding : ∀ sample, feasible sample → ∀ x,
      (sample x).toOuterMeasure (Verity.Commitment.equivocation check) ≤ β)
    (hide : Claims.Hm96Hiding deployedLeaf.My deployedLeaf.cs δ)
    (large : 25 ≤ least) (small : least ≤ 35) (blocks : ∀ x, blockLog C (statement x) + 3 ≤ least)
    (pos : τ ≠ 0) (fin : τ ≠ ⊤)
    (bound : ∀ x, let α := prefixError C (statement x) least δ
                  let ε := max α (logError δ)
                  (2⁻¹ : ℝ≥0∞)^(k x) + ↑(maskedChallengeBits (constraints C (statement x) least) + 1) *
                    (ε + ε + α + τ) + β / τ ≤ η) :
    Simulated (fun v x => checkedExecution C (statement x) least size (receipt v x) check
      (prior v x) (q v x)) (fun x => Relation D RowOp.eval commit (statement x).toCircuitStatement)
      efficient (StatClose η) := by
  intro v
  refine ⟨_,cost v,?_⟩
  intro x a rel
  apply (checked_retry_simulation C (statement x) least size (receipt v x) check hide
    large small (blocks x) (dummy x) (prior v x) (q v x) (k x) pos fin a rel).mono
  refine le_trans (add_le_add le_rfl ?_) (bound x)
  rw [div_eq_mul_inv,div_eq_mul_inv]
  exact mul_le_mul_left (binding _ (reduction v) x) _

/-- A single simulator across all supported witnesses. The assumptions
about challenge selection and simulator cost mention only public data.
The cost includes restarting the verifier at the same prior state. -/
theorem probe_simulated {Public Auditor : Type}
    (statement : Public → DecidedStatement D commit)
    (dummy : Public → Witness) (prior : Auditor → Public → PMF T)
    (peer : Auditor → Public → T → Endpoint Party Bool A) (stop : A)
    (trials : Public → Nat)
    (efficient : (Public → PMF (T × Interruptions Party Bool A)) → Prop)
    (cost : ∀ v, efficient (fun x => probeSimulator C (statement x) least (dummy x)
      (prior v x) (peer v x) stop (trials x)))
    {δ ε : ℝ≥0∞} (hide : Claims.Hm96Hiding deployedLeaf.My deployedLeaf.cs δ)
    (large : 25 ≤ least) (small : least ≤ 35) (blocks : ∀ x, blockLog C (statement x) + 3 ≤ least)
    (bound : ∀ v x, (∑' t, prior v x t *
      (recordRisk (trials x) (fun r => (maskedChallenges C (statement x) least (dummy x) (peer v x t) r).length) +
       trials x * challengeConflict C (statement x) least (dummy x) (peer v x t))) +
      prefixError C (statement x) least δ + max (prefixError C (statement x) least δ) (logError δ) ≤ ε) :
    Simulated (fun v x => maskedExecution C (statement x) least (prior v x) (peer v x))
      (fun x => Relation D RowOp.eval commit (statement x).toCircuitStatement) efficient (StatClose ε) := by
  intro v
  refine ⟨_,cost v,?_⟩
  intro x a rel
  refine StatClose.mono ?_ (bound v x)
  apply probe_simulation C (statement x) least hide large small (blocks x)
    (dummy x) (prior v x) (peer v x) stop (trials x) a rel
  exact ENNReal.tsum_le_tsum fun t => mul_le_mul_right
    (probeMiss_le C (statement x) least (dummy x) (peer v x t) (trials x)) (prior v x t)

end Constructions.FlockTyped.Deployed
