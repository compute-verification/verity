module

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

/-- Deliver the masked prover's replies bit by bit. A new challenge
reaches the prover only when its entire frame has arrived. -/
noncomputable def maskedBits (a : Witness) (r : Tape) :=
  sendFrames (maskedPeer numberCodec 128 digestCodec 512 D commit setup (encode C · least)
    (maskSlot C) lagrange skip pinned packing omega _root_.Flock.Zk.PAD_C sizedNode sizedLeaf sizedTau
    1536 innerPoint low s a r) (drawWidths (scheduleM))

theorem masked_bit_log (a : Witness) (r : Tape) (q : Endpoint Party Bool A) (c : Draw)
    (pre : sentValues verifier (connect prover verifier (maskedBits C s least a r) q).1 <+:
      (maskedSessionDraws numberCodec 128 c.1).flatten) :
    (connect prover verifier (maskedBits C s least a r) q).1 =
      Phase.bitView (scheduleM) q (sessionLog C s least a c r) := by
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
        (maskedSessionDraws numberCodec 128 (c t).1).flatten} ≤ η) :
    StatClose (η + max (prefixError C s least δ) (logError δ))
      (prior.bind fun t => (PMF.uniformOfFintype (Tape)).map fun r =>
        (t,maskedInterruptions C s least a r (q t)))
      (prior.bind fun t => ((PMF.uniformOfFintype (Randomness)).map
        (simulatorTranscript C s least dummy (c t))).map fun log =>
          replayView prover verifier (Phase.bitView (scheduleM)) q (t,log)) := by
  apply StatClose.bind_right
  intro t
  have h := session_simulation C s least hide ((covered_iff C s least).mpr ⟨large,small,blocks⟩)
    dummy (c t) a rel
  unfold realLog at h
  exact fixed_interruptions (PMF.uniformOfFintype (Tape)) (PMF.uniformOfFintype (Randomness))
    (maskedBits C s least a) (scheduleM) q t (maskedSessionDraws numberCodec 128 (c t).1).flatten
    (sessionLog C s least a (c t)) (simulatorTranscript C s least dummy (c t)) h (deviation t)
    (fun r => masked_bit_log C s least a r (q t) (c t))

/-- Fix the challenge tape at the start, but let the auditor choose
whether to continue after each bit. No deviation term or distributional
assumption on the challenges is needed. -/
theorem masked_stopping_simulation {δ : ℝ≥0∞}
    (hide : Claims.Hm96Hiding deployedLeaf.My deployedLeaf.cs δ)
    (large : 25 ≤ least) (small : least ≤ 35) (blocks : blockLog C s + 3 ≤ least)
    (dummy : Witness) (prior : PMF T) (q : T → Endpoint Party Bool A) (stop : A) (c : T → Draw)
    (a : Witness) (rel : Relation D RowOp.eval commit s.toCircuitStatement a) :
    let peer := fun t => supply stop (q t) (maskedSessionDraws numberCodec 128 (c t).1).flatten
    StatClose (max (prefixError C s least δ) (logError δ))
      (prior.bind fun t => (PMF.uniformOfFintype (Tape)).map fun r =>
        (t,maskedInterruptions C s least a r (peer t)))
      (prior.bind fun t => ((PMF.uniformOfFintype (Randomness)).map
        (simulatorTranscript C s least dummy (c t))).map fun log =>
          replayView prover verifier (Phase.bitView (scheduleM)) peer (t,log)) := by
  intro peer
  rw [← zero_add (max (prefixError C s least δ) (logError δ))]
  apply masked_interruptions_simulation C s least hide large small blocks dummy prior peer c a rel
  intro t
  simp only [peer,sentValues_supply_prefix,not_true,Set.ofPred_false]
  simp

end Constructions.FlockTyped.Deployed
