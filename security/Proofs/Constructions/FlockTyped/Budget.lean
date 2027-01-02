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

/-- The public sizes and the frame boundaries follow from the check
alone. No delivery or honesty hypothesis is needed. -/
theorem checkBits_frames (c : SessionCoins F128 shape) (fit : c.Fit) (ms : List Message)
    (ok : checkBits C s least (c,some ms) = true) :
    ms.map List.length = Frame.replyBits 128 512 1536 shape ∧
      Frame.consume (plainFraming shape).tests ms = some [] := by
  rw [checkBits_eq,Option.bind_some,Option.any_eq_true] at ok
  obtain ⟨m,read,pass⟩ := ok
  constructor
  · have widths := Format.session_widths numberCodec 128 number_length digestCodec 512
      (bytes_length 64) shape
    rw [widths.all read]
    exact Frame.checked_replay low numberCodec 128 number_length digestCodec 512
      (bytes_length 64) packing omega sizedNode sizedLeaf 1536 lagrange skip pinned
      shape m c fit pass
  · exact (plainFraming shape).correct.consumed read

/-- At any accepting run, the entire sequence of raw reply widths is public. -/
theorem projected_sizes {A : Type} (limit : Nat) (p : Endpoint Party Bool A)
    (c : SessionCoins F128 shape) (fit : c.Fit)
    (ok : (Endpoint.runAgainst verifier prover (projectedVerifier C s least limit c) p).any Prod.fst = true) :
    ∃ ms, projectedReplies C s least limit p c = some ms ∧
      ms.map List.length = Frame.replyBits 128 512 1536 shape := by
  rw [projectedVerifier_record] at ok
  cases h : projectedReplies C s least limit p c with
  | none => rw [h] at ok; contradiction
  | some ms => exact ⟨ms,rfl,(checkBits_frames C s least c fit ms (h ▸ ok)).1⟩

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
    obtain ⟨large,within⟩ := (projectedReplies_budget C s least k n le p c ms).mp run
    refine ⟨?_,(Frame.budget_iff 128 512 1536 shape ms sizes k).mpr within⟩
    rw [projectedVerifier_record,large,← run,← projectedVerifier_record]
    exact h
  · rintro ⟨h,bound⟩
    obtain ⟨ms,run,sizes⟩ := projected_sizes C s least n p c fit h
    have small := (projectedReplies_budget C s least k n le p c ms).mpr
      ⟨run,(Frame.budget_iff 128 512 1536 shape ms sizes k).mp bound⟩
    rw [projectedVerifier_record,small,← run,← projectedVerifier_record]
    exact h

end Constructions.FlockTyped.Deployed
