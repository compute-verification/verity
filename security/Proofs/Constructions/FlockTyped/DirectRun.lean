module
public import Proofs.Constructions.FlockTyped.StreamVerifier
public import Proofs.Constructions.FlockTyped.DirectComplete
public import Proofs.Constructions.FlockTyped.Budget

public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Verity.Security Rounds Rounds.Execution Common
open _root_.Flock (F128)
variable {D : CircuitDescription RowOp} {blindBits width : ℕ}
    {commit : Commitment (Bits blindBits) width} (C : CommitmentCircuit commit)
    (s : DecidedStatement D commit) (least : Nat)

local notation "setup" => (constraints C · least)
local notation "shape" => constraints C s least
open Endpoint Game

/-- Exact effect of compilation and transmission on the honest algorithm.
No relation hypothesis, challenge distribution or hash security is required. -/
theorem projected_iff_direct (limit : Nat) (a : Opening D (Blind := Bits blindBits))
    (tape : List Bool) (c : SessionCoins F128 shape) (fit : c.Fit) :
    (runAgainst verifier prover (projectedVerifier C s least limit c)
      (compiledProver C s least a tape)).any Prod.fst = true ↔
      tapeBits 1536 shape ≤ tape.length ∧ Frame.budget 128 512 1536 shape ≤ limit ∧
      IOP.accepts lagrange skip pinned packing omega low shape
        (IOP.prove lagrange skip pinned packing omega low shape (encode C s least a) c) c = true := by
  by_cases long : tapeBits 1536 shape ≤ tape.length
  case neg =>
    rw [iff_false_intro long,false_and,iff_false]
    intro ok
    obtain ⟨ms,run,_⟩ := projected_sizes C s least limit _ c fit ok
    exact long ((projected_transcript_iff C s least limit a tape c fit ms).mp run).1
  let n := max limit (frameLimit C s least [(tape,c)])
  have fits := (frameLimit_le_iff C s least [(tape,c)] a n).mp (le_max_right ..) (tape,c) (by simp)
  rw [projected_budget C s least limit n (le_max_left ..) _ c fit, and_iff_right long,
    ← bitVerifier_projected C s least n c fit, compiledProver_eq C s least a tape long,
    ← verifyBits,verifyBits_honest C s least n a tape c fit fits,
    ← IOP.replay_compiled (constraints := setup) (tableOf := (encode C · least)),
    IOP.replay_prove sizedNode sizedLeaf 1536 lagrange skip pinned packing omega low shape tape long
      (encode C s least a) c fit.1.2.1 fit.2.2.1, and_comm]

/-- With the public budget the sole extra condition is the salt supply. -/
theorem stream_iff_direct (a : Opening D (Blind := Bits blindBits))
    (tape : List Bool) (c : SessionCoins F128 shape) (fit : c.Fit) :
    verifyStream C s least c (proverBits C s least (Frame.budget 128 512 1536 shape)
      (compiledProver C s least a tape) c) = true ↔
      tapeBits 1536 shape ≤ tape.length ∧ IOP.accepts lagrange skip pinned packing omega low shape
        (IOP.prove lagrange skip pinned packing omega low shape (encode C s least a) c) c = true := by
  rw [verifyStream_run C s least _ le_rfl _ c fit,projected_iff_direct C s least _ a tape c fit,
    and_iff_right (le_refl _)]

end Constructions.FlockTyped.Deployed
