module
public import Proofs.Constructions.FlockTyped.ProjectedSession
public import Proofs.Constructions.FlockTyped.HonestFrames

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

theorem honest_sizes (lo : 22 ≤ (shape).m) (hi : (shape).m ≤ 35)
    (a : Opening D (Blind := Bits blindBits)) (tape : List Bool) (long : tapeBits 1536 shape ≤ tape.length)
    (c : SessionCoins F128 shape) (fit : c.Fit) :
    ((Format.session numberCodec 128 digestCodec 512 shape).write
      (session D commit setup (encode C · least) lagrange skip pinned packing omega
        sizedNode sizedLeaf 1536 low s a tape c)).map List.length = Frame.replyBits 128 512 1536 shape := by
  have h := Frame.honest_session numberCodec 128 number_length digestCodec 512
    (bytes_length 64) lagrange skip pinned packing omega sizedNode sizedLeaf 1536 low
    packing_facts.pack_bit D commit setup (encode C · least) s a lo hi
    tape long c fit
  refine Eq.trans ?_ h
  apply congrArg (List.map List.length)
  apply congrArg (Format.session numberCodec 128 digestCodec 512 shape).write
  rfl

/-- Exact delivery threshold, whether or not the verifier accepts.
Neither the witness nor the challenge values enter either bound. -/
theorem projected_honest_iff (lo : 22 ≤ (shape).m) (hi : (shape).m ≤ 35)
    (limit : Nat) (a : Opening D (Blind := Bits blindBits)) (tape : List Bool)
    (c : SessionCoins F128 shape) (fit : c.Fit) :
    (∃ ms, projectedReplies C s least limit (compiledProver C s least a tape) c = some ms) ↔
    tapeBits 1536 shape ≤ tape.length ∧ Frame.budget 128 512 1536 shape ≤ limit := by
  simp only [projected_transcript_iff C s least limit a tape c fit,
    IOP.compile_prove sizedNode sizedLeaf 1536 low lagrange skip pinned packing omega setup (encode C · least) s a,
    exists_and_left,exists_eq_left]
  refine and_congr_right fun long => ?_
  have sizes := honest_sizes C s least lo hi a tape long c fit
  rw [← Messages.session_eq] at sizes
  exact (Frame.budget_iff 128 512 1536 shape _ sizes limit).symm

/-- All observable directions and challenge bits for every interruption.
The prediction uses just the projected request, the public widths and a
single bit indicating tape sufficiency. A value-sensitive delivery guard
can reveal hidden payloads and is excluded. -/
theorem projected_traffic (lo : 22 ≤ (shape).m) (hi : (shape).m ≤ 35)
    (limit : Nat) (a : Opening D (Blind := Bits blindBits)) (tape : List Bool)
    (c : SessionCoins F128 shape) (fit : c.Fit)
    (ss : List Party) (guard : Delivery Party Bool → Bool)
    (blind : guard ⟨prover,verifier,false⟩ = guard ⟨prover,verifier,true⟩) :
    let net := Endpoint.peers verifier_ne_prover.symm (compiledProver C s least a tape) (projectedVerifier C s least limit c)
    (executePrefix net ss guard).1.map (fun e => hidePayload prover (e.src,e.value)) =
      if tapeBits 1536 shape ≤ tape.length then
        publicPrefix verifier prover ss guard (framedLog verifier prover limit (sessionRequest shape c)
          ((Frame.replyBits 128 512 1536 shape).map fun n => List.replicate n false))
      else [] := by
  intro net
  have idle : ∀ l, l ≠ verifier → l ≠ prover → ∃ x, net l = .done x :=
    fun l hv hp => Endpoint.peers_idle verifier_ne_prover.symm _ _ l hp hv
  rw [executePrefix_pair idle]
  change publicPrefix verifier prover ss guard (connect verifier prover (projectedVerifier C s least limit c)
    (compiledProver C s least a tape)).1 = _
  split
  · rename_i long
    apply publicPrefix_eq verifier_ne_prover blind ss
    rw [honest_bit_log C s least limit a tape long c fit]
    have fixed : (sessionRequest shape c).Nonadaptive := Network.request_nonadaptive _ _ _ _
    apply fixed.framedLog_map verifier prover limit _ (by simp [hidePayload])
    simp [Messages.session_eq,List.map_map,Function.comp_def,honest_sizes C s least lo hi a tape long c fit]
  · rename_i short
    rw [compiledProver,ite_eq_right short]
    cases projectedVerifier C s least limit c <;> simp [publicPrefix,permitted,connect]

end Constructions.FlockTyped.Deployed
