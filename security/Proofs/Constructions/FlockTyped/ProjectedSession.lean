module
public import Proofs.Constructions.FlockTyped.BitHonest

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

/-- A single public dummy opening reproduces every interrupted sender
sequence and challenge bit, even when a reply exceeds the budget.
This hides only the schedule. The prover's payloads are erased. -/
theorem projected_public_prefix (limit : Nat) (a : Opening D (Blind := Bits blindBits))
    (tape : List Bool) (c : SessionCoins F128 shape) (fit : c.Fit)
    (ss : List Party) (guard : Endpoint.Delivery Party Bool → Bool)
    (blind : guard ⟨prover,verifier,false⟩ = guard ⟨prover,verifier,true⟩) :
    let visible := fun x t =>
      let net := Endpoint.peers verifier_ne_prover.symm (compiledProver C s least x t) (projectedVerifier shape limit c)
      (Endpoint.executePrefix net ss guard).1.map fun e => Endpoint.hidePayload prover (e.src,e.value)
    visible a tape =
      visible (fun _ => false,fun _ _ => false) (List.replicate tape.length false) := by
  exact honest_public_prefix C s least limit _ _ _ _ (by simp) c fit ss guard blind

/-- Every delivered frame is exactly the encoding of the compiled IOP
response, including both repetitions and their shared initial commitment.
An undersized salt tape stops before the first bit. -/
theorem projected_transcript_iff (limit : Nat)
    (a : Opening D (Blind := Bits blindBits)) (tape : List Bool)
    (c : SessionCoins F128 shape) (fit : c.Fit) (ms : List Message) :
    projectedReplies shape limit (compiledProver C s least a tape) c = some ms ↔
      tapeBits 1536 shape ≤ tape.length ∧
      ms = (Format.session numberCodec 128 digestCodec 512 shape).write
        (session D commit setup (encode C · least) lagrange skip pinned packing omega
          sizedNode sizedLeaf 1536 low s a tape c) ∧
      ∀ m ∈ ms, m.length ≤ limit := by
  refine (plainFraming shape).complete_iff verifier prover (sessionRequest shape c) limit
    (compiledProver C s least a tape) _ _ ms ?_ ?_
  · intro n fits enough
    exact projectedReplies_honest C s least n a tape enough c fit fits
  · intro n _ short
    rw [compiledProver,ite_eq_right short]
    exact projectedSession_stopped shape n c none

/-- In either terminal query, only the addresses affect honest replies.
The result includes refusal for any frame limit or salt tape. The verifier
still needs its own batching challenges to decide the equations. -/
theorem projectedReplies_terminal (limit : Nat)
    (a : Opening D (Blind := Bits blindBits)) (tape : List Bool)
    (c : SessionCoins F128 shape) (x y : QueryCoins F128) (fit : c.Fit)
    (fit' : ({c with first.opening.query := x, second.opening.query := y} :
      SessionCoins F128 shape).Fit)
    (left : positions low ((schedule (shape).m).getLastD noLevel) x.queries =
      positions low ((schedule (shape).m).getLastD noLevel) c.first.opening.query.queries)
    (right : positions low ((schedule (shape).m).getLastD noLevel) y.queries =
      positions low ((schedule (shape).m).getLastD noLevel) c.second.opening.query.queries) :
    projectedReplies shape limit (compiledProver C s least a tape)
        {c with first.opening.query := x, second.opening.query := y} =
      projectedReplies shape limit (compiledProver C s least a tape) c := by
  apply Option.ext
  intro ms
  rw [projected_transcript_iff C s least limit a tape _ fit' ms,
    projected_transcript_iff C s least limit a tape _ fit ms]
  let sch := schedule (shape).m
  have last : sch.getD (sch.length-1) noLevel = sch.getLastD noLevel := by
    simp only [List.getD_eq_getElem?_getD,List.getLastD_eq_getLast?,List.getLast?_eq_getElem?]
  have h := IOP.compileM_terminal (M := Id) 1536 low (IOP.prepareTree sizedNode sizedLeaf)
    Merkle.Tree.cap answersAt lagrange skip pinned packing omega sch (IOP.encode packing omega)
    (encode C s least a) tape c x y
    (by rw [IOP.requestAt,IOP.requestAt,last]; exact congrArg (_,·) left)
    (by rw [IOP.requestAt,IOP.requestAt,last]; exact congrArg (_,·) right)
  dsimp only at h
  rw [← IOP.compile_prove (constraints := setup) (tableOf := (encode C · least)),
    ← IOP.compile_prove (constraints := setup) (tableOf := (encode C · least))]
  unfold IOP.compile
  rw [h]

end Constructions.FlockTyped.Deployed
