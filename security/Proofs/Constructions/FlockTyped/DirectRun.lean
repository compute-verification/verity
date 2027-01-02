module
public import Proofs.Constructions.FlockTyped.DirectComplete
public import Proofs.Constructions.FlockTyped.Budget
public import Proofs.Constructions.FlockTyped.ProjectedSession
import security.Proofs.Transfer.Finite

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
    (runAgainst verifier prover (projectedVerifier shape limit c)
      (compiledProver C s least a tape)).any Prod.fst = true ↔
      tapeBits 1536 shape ≤ tape.length ∧ Frame.budget 128 512 1536 shape ≤ limit ∧
      IOP.accepts lagrange skip pinned packing omega low shape
        (IOP.prove lagrange skip pinned packing omega low shape (encode C s least a) c) c = true := by
  by_cases long : tapeBits 1536 shape ≤ tape.length
  case neg =>
    rw [iff_false_intro long,false_and,iff_false]
    intro ok
    obtain ⟨ms,run,_⟩ := projected_sizes shape limit _ c fit ok
    exact long ((projected_transcript_iff C s least limit a tape c fit ms).mp run).1
  obtain ⟨n,le,fits⟩ := Frame.exists_limit limit ((Format.session numberCodec 128 digestCodec 512 shape).write
    (session D commit setup (encode C · least) lagrange skip pinned packing omega sizedNode sizedLeaf
      1536 low s a tape c))
  rw [projected_budget shape limit n le _ c fit, and_iff_right long,
    projectedVerifier_replay,projectedExchange_honest C s least n a tape long c fit fits,Option.any_some,
    ← IOP.compile_prove (constraints := setup) (tableOf := (encode C · least)),
    IOP.replay_prove sizedNode sizedLeaf 1536 lagrange skip pinned packing omega low shape tape long
      (encode C s least a) c fit.1.2.1 fit.2.2.1, and_comm]

/-- The verifier can choose its frame limit before any witness, tape or challenge is known. -/
theorem projected_complete_at_budget (large : 22 ≤ least) (small : least ≤ 35)
    (space : (maskSlot C s).start + 2 ^ maskLog ≤ 2 ^ 35) :
    let draws := uniformDraws everyNumber 1536 shape
    ∀ limit ≥ Frame.budget 128 512 1536 shape,
      Complete (Statement := Unit) (fun _ a => Relation D RowOp.eval commit s.toCircuitStatement a)
        (fun _ a tape => compiledProver C s least a tape) id
        (fun p c _ => (Endpoint.runAgainst verifier prover (projectedVerifier shape limit c) p).any Prod.fst)
        (fun _ accepted => accepted = true) (fun _ _ event => hits draws event ≤ draws.length / 2 ^ 122) := by
  intro draws limit h x a rel
  let cs := everySession everyNumber shape
  let ts := seqs [false,true] (tapeBits 1536 shape)
  let missed := fun c : SessionCoins F128 shape =>
    ¬ IOP.accepts lagrange skip pinned packing omega low shape
      (IOP.prove lagrange skip pinned packing omega low shape (encode C s least a) c) c = true
  have bound : hits cs missed ≤ cs.length / 2^122 := iop_complete C s least large small space x a rel
  refine le_trans (b := ts.length * hits cs missed) ?_ ?_
  · apply le_of_eq
    dsimp only [draws,uniformDraws,Transfer.pairs]
    rw [hits.rows,← sum_const ts]
    refine congrArg List.sum (List.map_congr_left fun t ht => hits_congr cs fun c hc => not_congr ?_)
    have drawn := drawn_uniform (elements := everyNumber) 1536 shape (t,c)
      (Transfer.pairs_mem.mpr ⟨ht,hc⟩)
    exact (projected_iff_direct C s least limit a t c ⟨drawn.1,drawn.2.1⟩).trans
      ((and_iff_right drawn.2.2).trans (and_iff_right h))
  · dsimp only [draws,uniformDraws]
    rw [Transfer.pairs_length,Nat.le_div_iff_mul_le (by decide),Nat.mul_assoc]
    exact Nat.mul_le_mul_left _ ((Nat.le_div_iff_mul_le (by decide)).mp bound)

end Constructions.FlockTyped.Deployed
