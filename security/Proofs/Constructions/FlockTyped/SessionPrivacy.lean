module

public import security.Definitions.Argument
public import constructions.FlockTyped.MaskedIOP
public import Proofs.Constructions.FlockTyped.ChallengeTape
public import Proofs.Constructions.EndpointView
public import Proofs.Constructions.FlockTyped.BitView
public import Proofs.Constructions.FlockTyped.CommittedChallenges
public import Proofs.Constructions.FlockTyped.Refusal

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Verity.Security Rounds Rounds.Execution Common
open _root_.Flock (F128)
open scoped ENNReal
variable {D : CircuitDescription RowOp} {blindBits width : ℕ}
  {commit : Commitment (Bits blindBits) width} (C : CommitmentCircuit commit)
  (s : DecidedStatement D commit) (least : Nat)

local notation "setup" => (constraints C · least)
local notation "shape" => constraints C s least
local notation "Draw" => FitCoins (E := F128) (constraints C s least)
local notation "Witness" => Opening D (Blind := Bits blindBits)
local notation "Log" => List (Party × Message)
local notation "repair" => trySuffixes numberCodec 128 deployed_codecs.long deployed_codecs.back
  pinned packing (maskSlot C s)

local notation "Tape" => Window F128 shape (maskSlot C s) 1536
local notation "Randomness" => SimWindow F128 shape (maskSlot C s) 1536

noncomputable def prefixError (δ : ℝ≥0∞) :=
  2 * (Fintype.card (SaltIndex shape) : ℝ≥0∞) * δ

private theorem stopped_log (c : Draw) (stop : c.1.stops packing pinned (maskSlot C s) = true)
    (a : Witness) (r : Tape) :
    sessionLog C s least a c r = Phase.transcript (maskedSessionTurns shape 128)
      (preReplies C s least a c r) (maskedSessionDraws numberCodec 128 c.1) := by
  unfold preReplies beforeOpenings
  rw [Nat.min_eq_left (stops_before_openings pinned packing (maskSlot C s) 128 c.1 stop)]
  exact masked_transcript numberCodec 128 digestCodec 512 D commit setup (encode C · least)
    (maskSlot C) lagrange skip pinned packing omega _root_.Flock.Zk.PAD_C sizedNode sizedLeaf sizedTau
    1536 innerPoint low s a (window r) c.1 deployed_codecs c.2

private theorem map_render {Ω M L : Type} (μ : PMF Ω) (f : Ω → L) (g : Ω → M) (render : M → L)
    (h : ∀ r, f r = render (g r)) : μ.map f = (μ.map g).map render := by
  rw [PMF.map_comp]
  exact congrArg (fun k => μ.map k) (funext h)

theorem stopped_simulation {δ : ℝ≥0∞} (hide : Claims.Hm96Hiding deployedLeaf.My deployedLeaf.cs δ)
    (cov : Covered D commit setup (maskSlot C) s) (dummy : Witness)
    (c : Draw) (stop : c.1.stops packing pinned (maskSlot C s) = true)
    (a : Witness) :
    StatClose (prefixError C s least δ) (realLog C s least a c) (realLog C s least dummy c) := by
  let render := fun ms => Phase.transcript (maskedSessionTurns shape 128) ms (maskedSessionDraws numberCodec 128 c.1)
  have law (w : Witness) : realLog C s least w c =
      ((PMF.uniformOfFintype (Tape)).map (preReplies C s least w c)).map render := by
    exact map_render (PMF.uniformOfFintype (Tape)) (sessionLog C s least w c)
      (preReplies C s least w c) render (stopped_log C s least c stop w)
  rw [law a, law dummy]
  exact (fixed_preReplies C s least hide cov a dummy c).map render

/-- A refused session is already a prefix. Run the dummy prover on
the exact challenges. Only a completed session needs simulated openings. -/
noncomputable def simulatorTranscript (dummy : Witness) (c : Draw) (u : Randomness) : Log :=
  if c.1.stops packing pinned (maskSlot C s) then sessionLog C s least dummy c u.dummy
  else renderTranscript numberCodec 128 digestCodec 512 pinned packing (maskSlot C s) c.1
    (simulate lagrange skip pinned packing omega _root_.Flock.Zk.PAD_C sizedNode sizedLeaf sizedTau
      1536 innerPoint low D commit setup (maskSlot C) s (simWindow 1536 u) c.1)

theorem session_simulation {δ : ℝ≥0∞} (hide : Claims.Hm96Hiding deployedLeaf.My deployedLeaf.cs δ)
    (cov : Covered D commit setup (maskSlot C) s) (dummy : Witness)
    (c : Draw)
    (a : Witness) (rel : Relation D RowOp.eval commit s.toCircuitStatement a) :
    StatClose (max (prefixError C s least δ) (logError δ)) (realLog C s least a c)
      ((PMF.uniformOfFintype (Randomness)).map (simulatorTranscript C s least dummy c)) := by
  unfold simulatorTranscript
  by_cases stop : c.1.stops packing pinned (maskSlot C s) = true
  · simp only [stop, ↓reduceIte]
    rw [SimWindow.uniform_dummy (sessionLog C s least dummy c)]
    exact (stopped_simulation C s least hide cov dummy c stop a).mono (le_max_left _ _)
  · have self : repair [] c = c := by
      have e := completeFrom_eq numberCodec 128 deployed_codecs.long deployed_codecs.back
        pinned packing (maskSlot C s) c c (fun _ _ => rfl)
      simp [trySuffixes, e, stop]
    have h := fixed_log_simulation C s least (sizedLeaf_hides hide) cov [] c
      (by rw [self]; exact Bool.eq_false_iff.mpr stop) a rel
    unfold simulatedLog simulated at h
    rw [PMF.monad_map_eq_map, PMF.map_comp, self] at h
    simp only [stop]
    exact h.mono (le_max_right _ _)

/-- Any public distribution of challenges, including one that always
causes refusal. The view includes the actual verifier result or its absence. -/
theorem session_view_simulation {δ : ℝ≥0∞} (hide : Claims.Hm96Hiding deployedLeaf.My deployedLeaf.cs δ)
    (large : 25 ≤ least) (small : least ≤ 35) (blocks : blockLog C s + 3 ≤ least)
    (dummy : Witness) (draws : PMF (Draw))
    (a : Witness) (rel : Relation D RowOp.eval commit s.toCircuitStatement a) :
    StatClose (max (prefixError C s least δ) (logError δ))
      ((draws.bind fun c => (realLog C s least a c).map (Prod.mk c)).map (maskedView C s least))
      ((draws.bind fun c => ((PMF.uniformOfFintype (Randomness)).map
        (simulatorTranscript C s least dummy c)).map (Prod.mk c)).map (maskedView C s least)) := by
  apply StatClose.map
  apply StatClose.bind_right
  intro c
  exact (session_simulation C s least hide ((covered_iff C s least).mpr ⟨large, small, blocks⟩)
    dummy c a rel).map (Prod.mk c)

open Endpoint
variable {A : Type}
local notation "scheduleM" => maskedSessionTurns shape 128

def compiledMaskedResponse (a : Witness) (r : Tape) (c : MaskedSessionCoins F128 (shape)) :=
  let t := window r
  let tables := IOP.maskedTables low lagrange skip pinned packing omega _root_.Flock.Zk.PAD_C (shape)
    (maskSlot C s) (encode C s least a) t c
  IOP.compileMasked sizedNode sizedLeaf sizedTau 1536 innerPoint low packing t.salts c tables

theorem compiledMaskedResponse_eq (a : Witness) (r : Tape) (c : MaskedSessionCoins F128 (shape)) :
    compiledMaskedResponse C s least a r c =
      (maskedResponse D commit setup (encode C · least) (maskSlot C) lagrange skip pinned packing omega
        _root_.Flock.Zk.PAD_C sizedNode sizedLeaf sizedTau 1536 innerPoint low s a (window r) c).1 :=
  congrArg Prod.fst (IOP.compile_maskedTables sizedNode sizedLeaf sizedTau
    1536 innerPoint low lagrange skip pinned packing omega _root_.Flock.Zk.PAD_C setup
    (encode C · least) (maskSlot C) s a (window r) c)

/-- Real and simulated senders share the refusal test and the writer.
A refused turn does not evaluate the response. -/
def maskedReplyAt (c : MaskedSessionCoins F128 (shape)) (k : Nat)
    (answer : Unit → MaskedSessionResponse (ByteDigest 64) F128 (shape)) : Option Message :=
  if releaseReply (shape) pinned packing (maskSlot C s) c k then
    ((Format.maskedSession numberCodec 128 digestCodec 512 (shape)).write (answer ()))[k]?
  else none

/-- The public request determines which reply is due. Only the received
challenge prefix and the prover's own randomness supply its contents. -/
def maskedProgramReply (a : Witness) (r : Tape) (k : Nat) (bs : Message) : Option Message := do
  let c ← readMaskedPrefix (shape) bs
  maskedReplyAt C s least c k fun _ => compiledMaskedResponse C s least a r c

local notation "referenceReply" => fun a r k (c : MaskedSessionCoins F128 (shape)) =>
  ite (k < sentBefore (scheduleM) (MaskedSessionCoins.stopsAt pinned packing (maskSlot C s) 128 c))
    (maskedSessionMessages numberCodec 128 digestCodec 512 (shape)
      (Prod.fst (maskedResponse D commit setup (encode C · least) (maskSlot C) lagrange skip pinned packing omega
        _root_.Flock.Zk.PAD_C sizedNode sizedLeaf sizedTau 1536 innerPoint low s a (window r) c)))[k]?
    none

theorem maskedProgramReply_eq (a : Witness) (r : Tape) (k : Nat) (bs : Message)
    (short : bs.length ≤ (maskedChallengeTape (shape) (zeroMaskedCoins (shape))).length) :
    maskedProgramReply C s least a r k bs = (referenceReply) a r k (completeMaskedCoins numberCodec 128 (shape) bs) := by
  simp only [maskedProgramReply,readMaskedPrefix_eq (shape) bs short,Option.bind_eq_bind,Option.bind_some,
    maskedReplyAt,← Messages.maskedSession_eq numberCodec 128 digestCodec 512 (shape),
    compiledMaskedResponse_eq,releaseReply_eq]

theorem masked_answers (S : Constraints) (reply : Nat → Message → Option Message) :
    answerTo verifier reply (Network.maskedRequest numberCodec 128 S (zeroMaskedCoins S)) 0 [] =
      sendFrames (Phase.serve (fun i ms => reply i (split (maskedSessionTurns S 128) ms.tail).2.flatten)
        (maskedSessionTurns S 128) 0 [[]]) (drawWidths (maskedSessionTurns S 128)) := by
  let z := zeroMaskedCoins (E := F128) S
  have fit : z.Fit := zeroMaskedCoins_fit S
  have widths := maskedSessionDraws_widths numberCodec 128 deployed_codecs.long deployed_codecs.back S z fit
  rw [← answerTo_fragment,maskedRequest_eq S z fit,answerTo_fragment]
  exact Phase.answerTo_request reply (maskedSessionTurns S 128) _ _ [] [] 0 widths (fun _ => rfl)

/-- The zero challenges supply the public request's shape. The verifier
supplies all the challenge bits actually used by the prover. -/
def maskedBits (a : Witness) (r : Tape) :=
  answerTo verifier (maskedProgramReply C s least a r)
    (Network.maskedRequest numberCodec 128 (shape) (zeroMaskedCoins (shape))) 0 []

/-- Equality of endpoints, including early refusals, before selecting
the peer, the delivery schedule or any interruptions. -/
theorem maskedBits_eq (a : Witness) (r : Tape) :
    maskedBits C s least a r =
      sendFrames (maskedPeer numberCodec 128 digestCodec 512 D commit setup (encode C · least)
        (maskSlot C) lagrange skip pinned packing omega _root_.Flock.Zk.PAD_C sizedNode sizedLeaf sizedTau
        1536 innerPoint low s a r) (drawWidths (scheduleM)) := by
  let z := zeroMaskedCoins (E := F128) (shape)
  let reply := fun k bs => (referenceReply) a r k (completeMaskedCoins numberCodec 128 (shape) bs)
  unfold maskedBits
  refine Eq.trans (answerTo_congr (n := (maskedChallengeTape (shape) z).length)
    (g := reply) _ _ _ _ ?_ ?_) ?_
  · intro answers
    rw [masked_sends (shape) z,List.length_nil,Nat.zero_add]
  · exact maskedProgramReply_eq C s least a r
  exact masked_answers (shape) reply

theorem masked_bit_log (a : Witness) (r : Tape) (q : Endpoint Party Bool A) (c : Draw)
    (pre : sentValues verifier (connect prover verifier (maskedBits C s least a r) q).1 <+:
      (maskedSessionDraws numberCodec 128 c.1).flatten) :
    (connect prover verifier (maskedBits C s least a r) q).1 =
      Phase.bitView (scheduleM) q (sessionLog C s least a c r) := by
  rw [maskedBits_eq] at pre ⊢
  let f := maskedHonestReply numberCodec 128 digestCodec 512 D commit setup (encode C · least)
    (maskSlot C) lagrange skip pinned packing omega _root_.Flock.Zk.PAD_C sizedNode sizedLeaf sizedTau
    1536 innerPoint low s a (window r)
  let ds := maskedSessionDraws numberCodec 128 c.1
  exact Phase.bitView_of_prefix (scheduleM) q f 0 [[]] (Phase.request (scheduleM) ds)
    (Phase.messageAuditor_prefix (scheduleM) ds q f 0 [[]]
      (maskedSessionDraws_widths numberCodec 128 deployed_codecs.long deployed_codecs.back shape c.1 c.2) pre)

noncomputable def maskedInterruptions (a : Witness) (r : Tape) (q : Endpoint Party Bool A) :=
  interruptions verifier (peers verifier_ne_prover.symm (maskedBits C s least a r) q)

variable {T : Type}

private theorem fixed_interruptions {Ω U : Type} (real : PMF Ω) (sim : PMF U)
    (p : Ω → Endpoint Party Bool (Option Unit))
    (ts : List Move) (q : T → Endpoint Party Bool A) (t : T) (ds : Message)
    (record : Ω → Log) (render : U → Log) {ε η : ℝ≥0∞}
    (close : StatClose ε (real.map record) (sim.map render))
    (small : real.toOuterMeasure {r | ¬ sentValues verifier (connect prover verifier (p r) (q t)).1 <+: ds} ≤ η)
    (law : ∀ r, sentValues verifier (connect prover verifier (p r) (q t)).1 <+: ds →
      (connect prover verifier (p r) (q t)).1 = Phase.bitView ts (q t) (record r)) :
    StatClose (η + ε)
      (real.map fun r => (t,interruptions verifier (peers verifier_ne_prover.symm (p r) (q t))))
      ((sim.map render).map fun log => replayView prover verifier (Phase.bitView ts) q (t,log)) :=
  replayView_close prover verifier real (fun r => peers verifier_ne_prover.symm (p r) (q t))
    (fun _ => peers_idle verifier_ne_prover.symm _ _) (Phase.bitView ts) q t (fun _ => rfl)
    record close _ small (fun r ok => (law r (Classical.byContradiction ok)).symm)

/-- Draw the verifier's prior state once. All interruptions concern the
same run with the same prover randomness. -/
noncomputable def maskedExecution (prior : PMF T) (q : T → Endpoint Party Bool A) (a : Witness) :=
  prior.bind fun t => (PMF.uniformOfFintype (Tape)).map fun r =>
    (t,maskedInterruptions C s least a r (q t))

/-- On a public refusal the dummy prover supplies the released prefix.
On a complete run the simulator computes the openings from public data. -/
def simulatedReply (dummy : Witness) (c : Draw) (u : Randomness) (k : Nat) : Option Message :=
  maskedReplyAt C s least c.1 k fun _ =>
    if c.1.stops packing pinned (maskSlot C s) then compiledMaskedResponse C s least dummy u.dummy c.1
    else simResponse lagrange skip pinned packing omega _root_.Flock.Zk.PAD_C sizedNode sizedLeaf sizedTau
      1536 innerPoint low D commit setup (maskSlot C) s (simWindow 1536 u) c.1

private theorem read_transcript (c : Draw) (ms : List Message) (k : Nat) :
    let n := sentBefore (scheduleM) (c.1.stopsAt pinned packing (maskSlot C s) 128)
    (sentValues prover (Phase.transcript (scheduleM) (ms.take n)
      (maskedSessionDraws numberCodec 128 c.1)))[k]? =
      if releaseReply (shape) pinned packing (maskSlot C s) c.1 k then ms[k]? else none := by
  intro n
  have hd : drawCount (scheduleM) ≤ (maskedSessionDraws numberCodec 128 c.1).length := by
    rw [← masked_draws_back numberCodec 128 (shape) c.1 c.2,drawsIn_length]
  have bound : n ≤ sendCount (scheduleM) := sentBefore_le _ _
  rw [Phase.sent_transcript _ _ _ hd,List.take_take,min_eq_right bound,List.getElem?_take]
  simp only [n,releaseReply_eq]

theorem simulatedReply_eq (dummy : Witness) (c : Draw) (u : Randomness) (k : Nat) :
    simulatedReply C s least dummy c u k =
      (sentValues prover (simulatorTranscript C s least dummy c u))[k]? := by
  unfold simulatorTranscript simulatedReply maskedReplyAt
  by_cases stop : c.1.stops packing pinned (maskSlot C s) = true
  · simp only [stop,↓reduceIte,compiledMaskedResponse_eq,← Messages.maskedSession_eq]
    rw [stopped_log C s least c stop]
    unfold preReplies beforeOpenings
    rw [Nat.min_eq_left (stops_before_openings pinned packing (maskSlot C s) 128 c.1 stop)]
    exact (read_transcript C s least c _ k).symm
  · simp only [stop,simulate,renderTranscript,Option.elim,← Messages.maskedSession_eq]
    exact (read_transcript C s least c _ k).symm

def simulatedBits (dummy : Witness) (c : Draw) (u : Randomness) :=
  answerTo verifier (fun i _ => simulatedReply C s least dummy c u i)
    (Network.maskedRequest numberCodec 128 (shape) (zeroMaskedCoins (shape))) 0 []

theorem simulatedBits_eq (dummy : Witness) (c : Draw) (u : Randomness)
    (q : Endpoint Party Bool A) :
    (connect prover verifier (simulatedBits C s least dummy c u) q).1 =
      Phase.bitView (scheduleM) q (simulatorTranscript C s least dummy c u) := by
  simp only [simulatedBits,masked_answers,simulatedReply_eq]
  rfl

/-- The simulator uses the same execution and observations as the
prover. It knows the challenge vector before interacting with the peer. -/
noncomputable def maskedSimulator (dummy : Witness) (prior : PMF T)
    (q : T → Endpoint Party Bool A) (c : T → Draw) :=
  prior.bind fun t => (PMF.uniformOfFintype (Randomness)).map fun u =>
    (t,interruptions verifier (peers verifier_ne_prover.symm
      (simulatedBits C s least dummy (c t) u) (q t)))

theorem maskedSimulator_eq (dummy : Witness) (prior : PMF T)
    (q : T → Endpoint Party Bool A) (c : T → Draw) :
    maskedSimulator C s least dummy prior q c =
      prior.bind fun t => ((PMF.uniformOfFintype (Randomness)).map
        (simulatorTranscript C s least dummy (c t))).map fun log =>
          replayView prover verifier (Phase.bitView (scheduleM)) q (t,log) := by
  unfold maskedSimulator
  apply congrArg (PMF.bind prior)
  funext t
  rw [PMF.map_comp]
  apply congrArg (fun f => (PMF.uniformOfFintype (Randomness)).map f)
  funext u
  exact (replayView_of_log prover verifier
    (peers_idle verifier_ne_prover.symm (simulatedBits C s least dummy (c t) u) (q t))
    (Phase.bitView (scheduleM)) q t _ rfl (simulatedBits_eq C s least dummy (c t) u (q t)).symm).symm

/-- A single simulator for every valid opening and every interruption.
Only delivered challenge bits count towards deviation. A refusal by the
masked prover already has a simulation at that same challenge vector. -/
theorem masked_interruptions_simulation {δ η : ℝ≥0∞}
    (hide : Claims.Hm96Hiding deployedLeaf.My deployedLeaf.cs δ)
    (large : 25 ≤ least) (small : least ≤ 35) (blocks : blockLog C s + 3 ≤ least)
    (dummy : Witness) (prior : PMF T) (q : T → Endpoint Party Bool A) (c : T → Draw)
    (a : Witness) (rel : Relation D RowOp.eval commit s.toCircuitStatement a)
    (deviation : ∀ t, (PMF.uniformOfFintype (Tape)).toOuterMeasure {r | ¬ sentValues verifier
      (connect prover verifier (maskedBits C s least a r) (q t)).1 <+:
        maskedChallengeTape (shape) (c t).1} ≤ η) :
    StatClose (η + max (prefixError C s least δ) (logError δ))
      (maskedExecution C s least prior q a)
      (maskedSimulator C s least dummy prior q c) := by
  rw [maskedSimulator_eq]
  unfold maskedExecution
  apply StatClose.bind_right
  intro t
  have h := session_simulation C s least hide ((covered_iff C s least).mpr ⟨large,small,blocks⟩)
    dummy (c t) a rel
  unfold realLog at h
  have dev := deviation t
  rw [maskedChallengeTape_eq _ _ (c t).2] at dev
  exact fixed_interruptions (PMF.uniformOfFintype (Tape)) (PMF.uniformOfFintype (Randomness))
    (maskedBits C s least a) (scheduleM) q t (maskedSessionDraws numberCodec 128 (c t).1).flatten
    (sessionLog C s least a (c t)) (simulatorTranscript C s least dummy (c t)) h dev
    (fun r => masked_bit_log C s least a r (q t) (c t))

/-- Fix the challenge tape at the start, but let the auditor choose
whether to continue after each bit. No deviation term or distributional
assumption on the challenges is needed. -/
theorem masked_stopping_simulation {δ : ℝ≥0∞}
    (hide : Claims.Hm96Hiding deployedLeaf.My deployedLeaf.cs δ)
    (large : 25 ≤ least) (small : least ≤ 35) (blocks : blockLog C s + 3 ≤ least)
    (dummy : Witness) (prior : PMF T) (q : T → Endpoint Party Bool A) (stop : A) (c : T → Draw)
    (a : Witness) (rel : Relation D RowOp.eval commit s.toCircuitStatement a) :
    let peer := fun t => supply stop (q t) (maskedChallengeTape (shape) (c t).1)
    StatClose (max (prefixError C s least δ) (logError δ))
      (maskedExecution C s least prior peer a)
      (maskedSimulator C s least dummy prior peer c) := by
  intro peer
  rw [← zero_add (max (prefixError C s least δ) (logError δ))]
  apply masked_interruptions_simulation C s least hide large small blocks dummy prior peer c a rel
  intro t
  simp only [peer,sentValues_supply_prefix,not_true,Set.ofPred_false]
  simp

/-- One simulator per verifier across the public family, in Core's
`Simulated` interface. The efficiency premise includes choosing the
challenge vector from public data and prior state, and replaying the view.
The deviation bound must hold for every valid opening. -/
theorem masked_simulated {Public Auditor : Type}
    (statement : Public → DecidedStatement D commit)
    (dummy : Public → Witness) (prior : Auditor → Public → PMF T)
    (peer : Auditor → Public → T → Endpoint Party Bool A)
    (draws : Auditor → (x : Public) → T → FitCoins (E := F128) (constraints C (statement x) least))
    (efficient : (Public → PMF (T × Interruptions Party Bool A)) → Prop)
    (cost : ∀ v, efficient (fun x => maskedSimulator C (statement x) least (dummy x)
      (prior v x) (peer v x) (draws v x)))
    {δ η ε : ℝ≥0∞} (hide : Claims.Hm96Hiding deployedLeaf.My deployedLeaf.cs δ)
    (large : 25 ≤ least) (small : least ≤ 35) (blocks : ∀ x, blockLog C (statement x) + 3 ≤ least)
    (deviation : ∀ v x a, Relation D RowOp.eval commit (statement x).toCircuitStatement a →
      ∀ t, (PMF.uniformOfFintype (Window F128 (constraints C (statement x) least)
        (maskSlot C (statement x)) 1536)).toOuterMeasure {r | ¬ sentValues verifier
          (connect prover verifier (maskedBits C (statement x) least a r) (peer v x t)).1 <+:
          maskedChallengeTape _ (draws v x t).1} ≤ η)
    (bound : ∀ x, η + max (prefixError C (statement x) least δ) (logError δ) ≤ ε) :
    Simulated (fun v x => maskedExecution C (statement x) least (prior v x) (peer v x))
      (fun x => Relation D RowOp.eval commit (statement x).toCircuitStatement) efficient (StatClose ε) := by
  intro v
  refine ⟨_,cost v,?_⟩
  intro x a rel
  refine StatClose.mono ?_ (bound x)
  apply masked_interruptions_simulation C (statement x) least hide large small (blocks x)
    (dummy x) (prior v x) (peer v x) (draws v x) a rel
  exact deviation v x a rel

end Constructions.FlockTyped.Deployed
