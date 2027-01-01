module
public import Proofs.Constructions.FlockTyped.FixedReplay
public import Proofs.Constructions.FlockTyped.CheckedFrames
public import Proofs.Constructions.FlockTyped.SessionSize
public import Proofs.Constructions.FlockTyped.ProverBits
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Verity.Security Rounds Rounds.Execution Common
open _root_.Flock (F128)
variable {D : CircuitDescription RowOp} {blindBits width : ℕ}
    {commit : Commitment (Bits blindBits) width} (C : CommitmentCircuit commit)
    (s : DecidedStatement D commit) (least : Nat)

open Endpoint Game
local notation "shape" => constraints C s least
local notation "phase" => sessionPhase numberCodec 128 digestCodec 512 shape



/-- Replay exactly the prover bits delivered in a session. Cut once at
public offsets. The verifier checks every field, including
lengths. Challenges must come from the interaction. A buffer alone
cannot certify when the prover learned them. -/
def verifyStream (c : SessionCoins F128 shape) (xs : Message) : Bool :=
  let sizes := Frame.replyBits 128 512 1536 shape
  checkBits C s least (c,sizes.splitExact xs)

/-- Exact consumption even on arbitrary buffers. The input stream for
the online receiver excludes any send after the last requested bit. -/
theorem verifyStream_iff (limit : Nat) (c : SessionCoins F128 shape) (fit : c.Fit) (xs : Message) :
    checkBits C s least (c,readProverBits C s least limit c xs) = true ↔
      verifyStream C s least c xs = true ∧ Frame.budget 128 512 1536 shape ≤ limit := by
  unfold verifyStream readProverBits
  rw [checkBits_eq,checkBits_eq,← session_endpoint shape limit c fit,Phase.Checks.endpoint_eq,
    Frame.budget_all]
  have sizes := sessionPhase_exact numberCodec 128 deployed_codecs.long digestCodec 512
    deployed_codecs.longDigest shape
  exact Phase.fixed_replay (phase) (sessionPhase_stable ..) sizes limit c
    ((sessionPhase_fits ..).mpr fit) xs
    (fun m => Plain.replay lagrange skip pinned packing omega sizedNode sizedLeaf 1536 low shape m c)
    (Frame.replyBits 128 512 1536 shape) (fun m pass =>
      Frame.checked_replay low numberCodec 128 deployed_codecs.long digestCodec 512
        deployed_codecs.longDigest packing omega sizedNode sizedLeaf 1536 lagrange skip pinned
        (by decide) deployed_codecs.back shape m c fit pass)

/-- For any interactive peer the standalone verifier returns the online
verdict, including on refusals and partial deliveries. -/
theorem verifyStream_run {A : Type} (limit : Nat) (enough : Frame.budget 128 512 1536 shape ≤ limit)
    (p : Endpoint Party Bool A) (c : SessionCoins F128 shape) (fit : c.Fit) :
    verifyStream C s least c (proverBits C s least limit p c) =
      (runAgainst verifier prover (projectedVerifier C s least limit c) p).any Prod.fst := by
  apply Bool.eq_iff_iff.mpr
  rw [← checkProverBits_eq C s least limit p c fit,verifyStream_iff _ _ _ _ _ fit,and_iff_left enough]

end Constructions.FlockTyped.Deployed
