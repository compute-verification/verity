module

public import Proofs.Constructions.FlockTyped.RecordedCheck
public import Proofs.Constructions.FlockTyped.MaskedExtract
public import Proofs.Constructions.FlockTyped.WireMaskedReplay
public import Proofs.Constructions.FlockTyped.DeployedCodecs
public import Proofs.Constructions.FlockTyped.StatementLaw
public import security.Proofs.Argument

/-! The masked verifier on recorded messages. -/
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

end Constructions.FlockTyped.Deployed
