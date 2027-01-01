module
public import Proofs.Constructions.FlockTyped.CheckedFrames
public import Proofs.Constructions.FlockTyped.SessionSize
public import Proofs.Constructions.FlockTyped.ProjectedSession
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
local notation "phase" => sessionPhase numberCodec 128 digestCodec 512 shape

/-- At any accepting run, the entire sequence of raw reply widths is public. -/
theorem projected_sizes {A : Type} (limit : Nat) (p : Endpoint Party Bool A)
    (c : SessionCoins F128 shape) (fit : c.Fit)
    (ok : (Endpoint.runAgainst verifier prover (projectedVerifier C s least limit c) p).any Prod.fst = true) :
    ∃ ms, projectedReplies C s least limit p c = some ms ∧
      ms.map List.length = Frame.replyBits 128 512 1536 shape := by
  rw [projectedVerifier_replay,Option.any_eq_true] at ok
  obtain ⟨m,parsed,pass⟩ := ok
  obtain ⟨ms,run,read⟩ := Option.bind_eq_some_iff.mp parsed
  rw [← Replies.session_eq] at read
  have sizes := sessionPhase_exact numberCodec 128 deployed_codecs.long digestCodec 512 deployed_codecs.longDigest shape
  refine ⟨ms,run,((phase).reply_sizes sizes read).trans ?_⟩
  exact Frame.checked_replay low numberCodec 128 deployed_codecs.long digestCodec 512
    deployed_codecs.longDigest packing omega sizedNode sizedLeaf 1536 lagrange skip pinned
    (by decide) deployed_codecs.back shape m c fit pass

/-- Increasing the frame limit can change rejection to acceptance only at
the public budget. This holds even when the peer stops or sends invalid bits. -/
theorem projected_budget {A : Type} (k n : Nat) (le : k ≤ n) (p : Endpoint Party Bool A)
    (c : SessionCoins F128 shape) (fit : c.Fit) :
    (Endpoint.runAgainst verifier prover (projectedVerifier C s least k c) p).any Prod.fst = true ↔
    (Endpoint.runAgainst verifier prover (projectedVerifier C s least n c) p).any Prod.fst = true ∧
      Frame.budget 128 512 1536 shape ≤ k := by
  constructor
  · intro h
    obtain ⟨ms,run,sizes⟩ := projected_sizes C s least k p c fit h
    obtain ⟨large,within⟩ := (projectedReplies_budget C s least k n le p c fit ms).mp run
    refine ⟨?_,(Frame.budget_iff 128 512 1536 shape ms sizes k).mpr within⟩
    rw [projectedVerifier_record,large,← run,← projectedVerifier_record]
    exact h
  · rintro ⟨h,bound⟩
    obtain ⟨ms,run,sizes⟩ := projected_sizes C s least n p c fit h
    have small := (projectedReplies_budget C s least k n le p c fit ms).mpr
      ⟨run,(Frame.budget_iff 128 512 1536 shape ms sizes k).mp bound⟩
    rw [projectedVerifier_record,small,← run,← projectedVerifier_record]
    exact h

end Constructions.FlockTyped.Deployed
