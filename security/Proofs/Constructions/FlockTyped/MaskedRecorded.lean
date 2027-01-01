module

public import Proofs.Constructions.FlockTyped.RecordedCheck
public import Proofs.Constructions.FlockTyped.MaskedExtract
public import Proofs.Constructions.FlockTyped.WireMaskedReplay
public import Proofs.Constructions.FlockTyped.DeployedCodecs
public import Proofs.Constructions.FlockTyped.StatementLaw
public import security.Proofs.Argument

/-! The masked verifier and extractor on recorded messages. -/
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
local notation "Challenges" => MaskedSessionCoins F128 (constraints C s least)

def maskedRecorded (σ : Strategy) (c : Challenges) :=
  (c, chainMessages (maskedSessionTurns shape 128) σ (maskedSessionDraws numberCodec 128 c))

def maskedPasses (log : List (Option Message)) : Prop :=
  decideRecorded (maskedSessionTurns shape 128) (maskedChallengeBits shape) (maskedFrames shape).tests
    (Draws.maskedSession (Format.number wireNumber 128) shape)
    (Format.maskedSession wireNumber 128 wireDigest 512 shape).parse (replayMaskedMessages shape) log = true

/-- The executable verifier passes exactly when the log parses and
the mathematical verifier passes on the actual challenges. -/
theorem masked_recorded_iff (σ : Strategy) (c : Challenges) (fit : c.Fit) :
    maskedPasses C s least (maskedRecorded C s least σ c).2 ↔
      (maskedRunResponse numberCodec 128 digestCodec 512 D commit setup s σ c).any fun r =>
        maskedFlock D commit setup lagrange skip pinned packing omega Flock.Zk.PAD_C
          sizedNode sizedLeaf sizedTau 1536 innerPoint low s r c := by
  unfold maskedPasses maskedRecorded
  rw [decideRecorded_eq]
  change checkRecorded (maskedSessionTurns shape 128) (verifyMaskedMessages setup s) _ = true ↔ _
  rw [masked_messages_decision]
  exact (checkRecorded_run _ _ _ _).trans
    (masked_run_law numberCodec 128 digestCodec 512 D commit setup lagrange skip pinned packing
      omega Flock.Zk.PAD_C sizedNode sizedLeaf sizedTau 1536 innerPoint low s σ c deployed_codecs fit)

/-- The extractor decodes its own logs. A missing delivery makes
the corresponding rerun unavailable to row recovery. -/
noncomputable def recordedExtractor (rep : ℕ) (seed : List Challenges) :=
  (maskedExtractor sizedNode sizedLeaf 1536 Flock.Zk.PAD_C rep (decode C s least) seed).comap
    fun t : Challenges × List (Option Message) =>
      (t.1, (t.2.mapM id).bind fun ms =>
        (readMaskedSession numberCodec 128 digestCodec 512 shape).all
          (split (maskedSessionTurns shape 128) ms).1)

theorem recordedExtractor_usesSeed (rep : ℕ) :
    UsesSeed fun _ => recordedExtractor C s least rep := by
  intro x seed f g agree
  unfold recordedExtractor
  rw [Extractor.extract_comap, Extractor.extract_comap]
  apply maskedExtractor_usesSeed sizedNode sizedLeaf 1536 Flock.Zk.PAD_C rep (decode C s least) x seed
  intro c hc
  simp only [agree c hc]

theorem recordedExtractor_eq (rep : ℕ) (seed : List Challenges) (σ : Strategy) :
    (recordedExtractor C s least rep seed).extract (maskedRecorded C s least σ) =
      (maskedExtractor sizedNode sizedLeaf 1536 Flock.Zk.PAD_C rep (decode C s least) seed).extract
        (fun c => (c, maskedRunResponse numberCodec 128 digestCodec 512 D commit setup s σ c)) := by
  rw [recordedExtractor, Extractor.extract_comap]
  rfl

end Constructions.FlockTyped.Deployed
