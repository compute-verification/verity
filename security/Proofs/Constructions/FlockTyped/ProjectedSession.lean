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

/-- Changing the public budget can only remove a transcript containing
an oversized reply. Neither the challenges nor the peer need be honest. -/
theorem projectedReplies_budget {A : Type} (k n : Nat) (le : k ≤ n)
    (p : Endpoint Party Bool A) (c : SessionCoins F128 shape) (ms : List Message) :
    projectedReplies C s least k p c = some ms ↔
      projectedReplies C s least n p c = some ms ∧ ∀ m ∈ ms, m.length ≤ k := by
  exact (plainFraming shape).budget verifier prover (sessionRequest shape c) k n le p ms

/-- A single public dummy opening reproduces every interrupted sender
sequence and challenge bit, even when a reply exceeds the budget.
This hides only the schedule. The prover's payloads are erased. -/
theorem projected_public_prefix (limit : Nat) (a : Opening D (Blind := Bits blindBits))
    (tape : List Bool) (c : SessionCoins F128 shape) (fit : c.Fit)
    (ss : List Party) (guard : Endpoint.Delivery Party Bool → Bool)
    (blind : guard ⟨prover,verifier,false⟩ = guard ⟨prover,verifier,true⟩) :
    let visible := fun x t =>
      let net := Endpoint.peers verifier_ne_prover.symm (compiledProver C s least x t) (projectedVerifier C s least limit c)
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
    projectedReplies C s least limit (compiledProver C s least a tape) c = some ms ↔
      tapeBits 1536 shape ≤ tape.length ∧
      ms = sessionMessages numberCodec 128 digestCodec 512 shape (IOP.compile sizedNode sizedLeaf 1536 low tape c
        (IOP.prove lagrange skip pinned packing omega low shape (encode C s least a) c)) ∧
      ∀ m ∈ ms, m.length ≤ limit := by
  by_cases enough : tapeBits 1536 shape ≤ tape.length
  case neg =>
    rw [compiledProver,ite_eq_right enough,projectedReplies,projectedSession_stopped]
    simp [enough]
  rw [and_iff_right enough]
  obtain ⟨n,le,big⟩ := Frame.exists_limit limit (sessionMessages numberCodec 128 digestCodec 512 shape
    (session D commit setup (encode C · least) lagrange skip pinned packing omega sizedNode sizedLeaf 1536 low s a tape c))
  rw [projectedReplies_budget C s least limit n le _ _,
    projectedReplies_honest C s least n a tape enough c fit big,Option.some.injEq,
    IOP.compile_prove sizedNode sizedLeaf 1536 low lagrange skip pinned packing omega setup (encode C · least) s a]
  simp only [sessionMessages]
  exact and_congr_left' eq_comm

/-- Against any bit prover, failed transport and failed parsing reject.
For a parsed reply the additional tests beyond the IOP are precisely the
two authentications, provided direct reads agree on the addressed rows.
This equality alone does not extract tables fixed before the challenges. -/
theorem projectedVerifier_iop {A : Type} (limit : Nat)
    (p : Endpoint Party Bool A) (c : SessionCoins F128 shape)
    (initial : IOP.Codeword) (left right : Nat → IOP.Codeword)
    (same : ∀ m, projectedExchange C s least limit p c = some m →
      IOP.ReadsFrom low initial left m.first c.first m.openings.1 ∧
      IOP.ReadsFrom low initial right m.second c.second m.openings.2) :
    (Endpoint.runAgainst verifier prover (projectedVerifier C s least limit c) p).any Prod.fst =
      (projectedExchange C s least limit p c).any fun m =>
        let links := fun i => (link shape c.points i).lift (A := F128)
        let auth := IOP.authenticates omega low lagrange skip pinned packing sizedNode sizedLeaf 1536 m.root links
        IOP.accepts lagrange skip pinned packing omega low shape
          ⟨initial,IOP.interpret left m.first,IOP.interpret right m.second⟩ c &&
        auth m.first c.first m.openings.1 && auth m.second c.second m.openings.2 := by
  rw [projectedVerifier_replay C s least limit p c]
  refine any_parsed _ _ _ fun m h => ?_
  obtain ⟨first,second⟩ := same m h
  exact IOP.replay_eq_of_reads omega low lagrange skip pinned packing sizedNode sizedLeaf 1536
    m c initial left right first second

theorem verifier_schedule {A : Type} (p : Endpoint Party Bool A) (v : Endpoint Party Bool Bool) :
    (Endpoint.runAgainst verifier prover v p).any Prod.fst = true ↔
      ∃ (ss : List Party) (guard : Endpoint.Delivery Party Bool → Bool),
        (Endpoint.executePrefix (Endpoint.peers verifier_ne_prover.symm p v) ss guard).2 verifier =
          .done true := by
  let net := Endpoint.peers verifier_ne_prover.symm p v
  have idle : ∀ l, l ≠ verifier → l ≠ prover → ∃ x, net l = .done x :=
    fun l hv hp => Endpoint.peers_idle verifier_ne_prover.symm _ _ l hp hv
  rw [← Endpoint.runAgainst_return_iff idle]
  change _ ↔ (Endpoint.runAgainst verifier prover v p).map Prod.fst = some true
  cases Endpoint.runAgainst verifier prover v p <;> simp

/-- Acceptance in the extraction experiment is equivalent to reaching a
positive verifier return under some runtime schedule. Refusal can prevent
a return, but no choice of permissions can create a new positive return. -/
theorem projectedVerifier_schedule {A : Type} (limit : Nat) (p : Endpoint Party Bool A)
    (c : SessionCoins F128 shape) :
    checkBits C s least (c,projectedReplies C s least limit p c) = true ↔
      ∃ (ss : List Party) (guard : Endpoint.Delivery Party Bool → Bool),
        (Endpoint.executePrefix (Endpoint.peers verifier_ne_prover.symm p (projectedVerifier C s least limit c)) ss guard).2 verifier =
          .done true := by
  rw [← projectedVerifier_record]
  exact verifier_schedule _ _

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
    projectedReplies C s least limit (compiledProver C s least a tape)
        {c with first.opening.query := x, second.opening.query := y} =
      projectedReplies C s least limit (compiledProver C s least a tape) c := by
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
  unfold IOP.compile
  rw [h]

end Constructions.FlockTyped.Deployed
