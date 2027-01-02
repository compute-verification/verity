module
public import Proofs.Constructions.FlockTyped.InputFrames
public import Proofs.Constructions.FlockTyped.Budget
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
  refine List.any_splitExact xs (Frame.replyBits 128 512 1536 shape)
    (readProverBits C s least limit c xs) (fun ms => checkBits C s least (c,some ms)) _ ?_
  intro ms pass
  obtain ⟨sizes,frames⟩ := checkBits_frames C s least c fit ms pass
  refine ⟨sizes,?_⟩
  rw [readProverBits,Option.join_eq_some_iff,← session_endpoint shape limit c fit,Phase.frames,
    Phase.input_frames _ _ _ _ _ _ (sessionPhase_stable ..).closed (phase).length_readers
      ((phase).length_draws c ((sessionPhase_fits ..).mpr fit)),
    and_iff_right frames,Frame.budget_iff 128 512 1536 shape ms sizes]

/-- For any interactive peer the standalone verifier returns the online
verdict, including on refusals and partial deliveries. -/
theorem verifyStream_run {A : Type} (limit : Nat) (enough : Frame.budget 128 512 1536 shape ≤ limit)
    (p : Endpoint Party Bool A) (c : SessionCoins F128 shape) (fit : c.Fit) :
    verifyStream C s least c (proverBits C s least limit p c) =
      (runAgainst verifier prover (projectedVerifier C s least limit c) p).any Prod.fst := by
  apply Bool.eq_iff_iff.mpr
  rw [← checkProverBits_eq C s least limit p c,verifyStream_iff _ _ _ _ _ fit,and_iff_left enough]

end Constructions.FlockTyped.Deployed
