module

public import Proofs.Constructions.FlockTyped.RecordedCheck
public import Proofs.Constructions.FlockTyped.WireMaskedReplay
public import Proofs.Constructions.FlockTyped.ZkSimulation
public import Proofs.Constructions.FlockTyped.DeployedCodecs
public import Proofs.Constructions.FlockTyped.MaskedStatementClosed
public import Proofs.Constructions.FlockTyped.DeployedKnowledgeSound
public import Proofs.Constructions.FlockTyped.ParseSound

/-! Security of the executable message verifiers. A rerun returns the public
challenges and the actual messages, including missing deliveries. The
extractor reads the messages itself. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Verity.Security Rounds Rounds.Execution Common
open _root_.Flock (F128)

variable {D : CircuitDescription RowOp} {blindBits width : ℕ}
  {commit : Commitment (Bits blindBits) width} (C : CommitmentCircuit commit)
  (s : DecidedStatement D commit) (least : Nat)

local notation "setup" => (constraints C · least)
local notation "shape" => constraints C s least

/-- The experiment records the public challenges and the messages at
each turn. A refusal is still observable as a missing delivery. -/
def recorded (σ : Strategy) (c : SessionCoins F128 shape) :=
  (c, chainMessages (sessionTurns shape 128) σ (sessionDraws numberCodec 128 c))

/-- State the live game independently of the draw distribution. -/
def PlainComplete (draws : List (List Bool × SessionCoins F128 shape)) (error : Nat) : Prop :=
    Complete (Statement := Unit) (fun _ a => Relation D RowOp.eval commit s.toCircuitStatement a)
      (fun _ a t => honestProver numberCodec 128 digestCodec 512 D commit setup (encode C · least)
        lagrange skip pinned packing omega sizedNode sizedLeaf 1536 low s a t) id
      (fun σ c _ => verdictRun (sessionTurns shape 128) (verifyMessages setup s) σ (sessionDraws numberCodec 128 c))
      (fun _ v => v = some [true]) (fun _ _ E => hits draws E ≤ error)

/-- Transfer any proved completeness bound, in particular the bound of
`conversation_statement_complete_deployed` at 1536 salt bits. -/
theorem plain_complete (draws : List (List Bool × SessionCoins F128 shape)) (error : Nat)
    (h : ConversationCompleteness numberCodec 128 digestCodec 512 D RowOp.eval commit setup
      (encode C · least) lagrange skip pinned packing omega sizedNode sizedLeaf 1536 low s draws error) :
    PlainComplete C s least draws error := by
  unfold PlainComplete
  rw [messages_decision]
  exact h

/-- Sixteen blocks give the 1024 mask words used in the rank bound. -/
theorem masked_complete (large : 25 ≤ least) (small : least ≤ 35) (blocks : blockLog C s + 4 ≤ least)
    (tapes : List (MaskedTape F128 shape)) (held : ∀ t ∈ tapes, t.Holds 1536) :
    let draws := maskedUniformDraws everyNumber tapes
    Complete (Statement := Unit) (fun _ a => Relation D RowOp.eval commit s.toCircuitStatement a)
      (fun _ a t => maskedHonestProver numberCodec 128 digestCodec 512 D commit setup (encode C · least)
        (maskSlot C) lagrange skip pinned packing omega Flock.Zk.PAD_C sizedNode sizedLeaf sizedTau
        1536 innerPoint low s a t) id
      (fun σ c _ => verdictRun (maskedSessionTurns shape 128) (verifyMaskedMessages setup s) σ
        (maskedSessionDraws numberCodec 128 c))
      (fun _ v => v = some [true]) (fun _ _ E => hits draws E ≤ draws.length / 2 ^ 122 +
        4 * (shape).m * draws.length / 2 ^ 128) := by
  dsimp only
  simp only [masked_messages_decision]
  have fits := (mask_le C s).trans (Nat.pow_le_pow_right (by decide : 0 < 2)
    (show blockLog C s ≤ 35 by omega))
  have many : 1024 ≤ ((maskSlot C s).words shape).length := by
    have words : 2 ^ (maskSlot C s).log / 128 = 2 ^ ((maskSlot C s).log - 7) := by
      change 2 ^ (13 : ℕ) / 128 = (2 ^ (13 - 7 : ℕ) : ℕ)
      decide
    rw [words_length, words]
    exact (mask_capacity_iff C s least 4 (by decide)).mpr blocks
  have h :=
    masked_conversation_statement_complete_closed numberCodec 128 digestCodec 512 C s omega sizedNode sizedLeaf
    1536 low deployed_codecs least large small fits many Flock.Zk.PAD_C sizedTau innerPoint tapes held
  dsimp only [MaskedConversationCompleteness, maskedVerdictAt] at h
  exact h

/-- The test on a log requires every turn and uses precisely the challenges
in that log. In particular it rejects a missing message. -/
def passes (log : List (Option Message)) : Prop :=
  decideRecorded (sessionTurns shape 128) (challengeBits shape) (plainFrames shape).tests
    (readSessionCoins wireNumber 128 shape) (Format.session wireNumber 128 wireDigest 512 shape).parse
    (replayMessages shape) log = true

theorem recorded_iff (σ : Strategy) (c : SessionCoins F128 shape) (fit : c.Fit) :
    passes C s least (recorded C s least σ c).2 ↔
      (response numberCodec 128 digestCodec 512 D commit setup s σ c).any fun r =>
        flock D commit setup lagrange skip pinned packing omega sizedNode sizedLeaf 1536 low s r c := by
  unfold passes recorded
  rw [decideRecorded_eq]
  change checkRecorded (sessionTurns shape 128) (verifyMessages setup s) _ = true ↔ _
  rw [messages_decision]
  exact (checkRecorded_run _ _ _ _).trans
    (run_law numberCodec 128 digestCodec 512 D commit setup lagrange skip pinned packing
      omega sizedNode sizedLeaf 1536 low s σ c deployed_codecs fit)

/-- Only decisions at well-shaped challenges can affect the four counted
events, including those computed from extractor reruns. -/
theorem on_fitted (reruns : Nat) (play : Run (E := F128) (Digest := ByteDigest 64) shape)
    (x : Unit) (bad bad' : SessionCoins F128 shape × List (SessionCoins F128 shape) → Prop)
    (agree : ∀ r : SessionCoins F128 shape × List (SessionCoins F128 shape), r.1.Fit → (bad r ↔ bad' r)) :
    let points := draws (draws coinList (24 + (shape).blocksLog)) 2
    let coins := runCoins D commit setup s coinList
    let within := withinBound lagrange skip pinned packing omega sizedNode sizedLeaf 1536 low shape
      (fun w l c => coinsBefore numberCodec 128 c (closeMove shape 128 w (l - 1))) points coins reruns play x
    within bad → within bad' := by
  intro points coins within
  have fits : ∀ r ∈ coins, r.opening.Fit shape := fit_repetitionProduct _ _ _
  exact withinBound_onSupport lagrange skip pinned packing omega sizedNode sizedLeaf 1536 low shape
    _ points coins reruns play play x bad bad' (fun _ _ => rfl)
    (fun r hr _ => agree r ⟨fits _ (sessions_rep hr 0), fits _ (sessions_rep hr 1)⟩)

/-- The extractor gets no additional oracle. It parses each recorded exchange
and uses the original seed. The running time of the exhaustive search is
unbounded. All four terms of the original error bound are retained. -/
theorem plain_knowledge_sound (large : 22 ≤ least) (small : least ≤ 35)
    (narrow : blockLog C s ≤ 35) (ports : s.ports.length ≤ 2 ^ 10)
    (reruns : Nat) (positive : 0 < reruns) :
    let points := draws (draws coinList (24 + (shape).blocksLog)) 2
    let coins := runCoins D commit setup s coinList
    KnowledgeSound (Statement := Unit) (Prover := Strategy)
      (fun _ a => Relation D RowOp.eval commit s.toCircuitStatement a) id
      (fun σ c _ => recorded C s least σ c)
      (fun _ t => passes C s least t.2) UsesSeed
      (fun σ => withinBound lagrange skip pinned packing omega sizedNode sizedLeaf 1536 low shape
        (fun w l c => coinsBefore numberCodec 128 c (closeMove shape 128 w (l - 1)))
        points coins reruns (response numberCodec 128 digestCodec 512 D commit setup s σ)) := by
  intro points coins
  have sound := knowledge_sound_deployed C numberCodec 128 digestCodec 512
    sizedNode sizedLeaf 1536 s least large small narrow ports reruns positive
  let parse := fun t : SessionCoins F128 shape × List (Option Message) =>
    (t.1, (t.2.mapM id).bind fun ms =>
      (readSession numberCodec 128 digestCodec 512 shape).all (split (sessionTurns shape 128) ms).1)
  exact knowledgeSound_parse (recorded C s least) parse SessionCoins.Fit
    (fun σ c _ fit => recorded_iff C s least σ c fit)
    (fun σ => on_fitted C s least reruns (response numberCodec 128 digestCodec 512 D commit setup s σ))
    sound

open Game
open scoped ENNReal

/-- The verifier knows its challenges, sees each delivery and may run the
decision procedure on the completed exchange. Silence leaves no verdict. -/
def maskedView (t : FitCoins (E := F128) shape × List (Party × Message)) :=
  let ts := maskedSessionTurns shape 128
  let sides := split ts (t.2.map Prod.snd)
  (t, if t.2.length = ts.length then some (verifyMaskedMessages setup s sides.2.flatten sides.1) else none)

/-- The same simulator serves every related opening. Including the result
of the executable verifier adds no statistical error. Challenges are drawn
up front. No efficiency bound on the simulator is asserted here. -/
theorem masked_view_simulation {δ : ℝ≥0∞} (hide : LeafHides sizedLeaf 1536 δ)
    (cov : Covered D commit setup (maskSlot C) s)
    (draws : PMF (FitCoins (E := F128) shape)) (refs : List (FitCoins (E := F128) shape))
    (a : Opening D (Blind := Bits blindBits)) (rel : Relation D RowOp.eval commit s.toCircuitStatement a) :
    let sl := maskSlot C s
    let tapes := PMF.uniformOfFintype (Window F128 shape sl 1536)
    let log := maskedLog numberCodec 128 digestCodec 512 D commit setup (encode C · least)
      (maskSlot C) lagrange skip pinned packing omega _root_.Flock.Zk.PAD_C sizedNode sizedLeaf sizedTau
      1536 innerPoint low s a
    let sim := simulated lagrange skip pinned packing omega _root_.Flock.Zk.PAD_C sizedNode sizedLeaf sizedTau
      1536 innerPoint low D commit setup (maskSlot C) s
    let repair := trySuffixes numberCodec 128 deployed_codecs.long deployed_codecs.back pinned packing sl refs
    StatClose (2 * (2 ^ 40 + 2 * 2 ^ 13 : ℕ) * δ + draws.toOuterMeasure {c | (repair c).1.stops packing pinned sl})
      ((draws.bind fun c => (tapes.map (log c)).map (Prod.mk c)).map (maskedView C s least))
      ((draws.bind fun c => ((sim ((),repair c)).map
        (renderTranscript numberCodec 128 digestCodec 512 pinned packing sl c.1)).map (Prod.mk c)).map
          (maskedView C s least)) := by
  exact (masked_transcript_simulation sizedNode sizedLeaf sizedTau 1536 low C least hide s cov
    numberCodec 128 digestCodec 512 deployed_codecs draws refs a rel).map _
end Constructions.FlockTyped.Deployed
