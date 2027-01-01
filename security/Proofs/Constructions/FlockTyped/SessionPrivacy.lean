module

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
noncomputable def sessionLog : Witness → Draw → Tape → Log := maskedLog numberCodec 128 digestCodec 512 D commit setup (encode C · least)
  (maskSlot C) lagrange skip pinned packing omega _root_.Flock.Zk.PAD_C sizedNode sizedLeaf sizedTau
  1536 innerPoint low s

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

end Constructions.FlockTyped.Deployed
