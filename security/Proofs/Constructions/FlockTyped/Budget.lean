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

/-- The verifier can choose its frame limit before any witness, tape or challenge is known. -/
theorem projected_complete_at_budget (large : 22 ≤ least) (small : least ≤ 35)
    (space : (maskSlot C s).start + 2 ^ maskLog ≤ 2 ^ 35) :
    let draws := uniformDraws everyNumber 1536 shape
    ∀ limit ≥ Frame.budget 128 512 1536 shape,
      Complete (Statement := Unit) (fun _ a => Relation D RowOp.eval commit s.toCircuitStatement a)
        (fun _ a tape => compiledProver C s least a tape) id
        (fun p c _ => (Endpoint.runAgainst verifier prover (projectedVerifier C s least limit c) p).any Prod.fst)
        (fun _ accepted => accepted = true) (fun _ _ event => hits draws event ≤ draws.length / 2 ^ 122) := by
  intro draws limit h x a rel
  let n := max limit (frameLimit C s least draws)
  have big := projected_complete C s least large small space n (le_max_right ..) x a rel
  refine le_trans (hits.mono_mem draws ?_) big
  intro d mem bad good
  have fit : d.2.Fit := ⟨(drawn_uniform 1536 _ d mem).1,(drawn_uniform 1536 _ d mem).2.1⟩
  exact bad ((projected_budget C s least limit n (le_max_left ..) _ d.2 fit).mpr ⟨good,h⟩)

end Constructions.FlockTyped.Deployed
