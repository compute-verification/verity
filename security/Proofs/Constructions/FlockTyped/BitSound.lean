module

public import Proofs.Constructions.FlockTyped.BitChannel
public import Proofs.Constructions.FlockTyped.DeployedEndpoint
public import Proofs.Constructions.FlockTyped.Live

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

theorem session_last (S : Constraints) (bits : Nat) : ∃ pre, sessionTurns S bits = pre ++ [.send] := by
  rw [sessionTurns_eq, show [Move.send, .send] = [Move.send] ++ [Move.send] from rfl,
    ← List.append_assoc, ← List.append_assoc]
  exact ⟨_,rfl⟩

/-- Communication up to the last reply. Both the verifier and the
extraction experiment use this endpoint. -/
def readBits (limit : Nat) (c : SessionCoins F128 shape) :
    Endpoint Party Bool (Option (List Message)) :=
  Phase.requestBits (sessionTurns shape 128)
    ((Frame.replyChecks 128 512 shape).map (Frame.receiveChecked prover limit))
    (sessionDraws wireNumber 128 c)

theorem readBits_eq (limit : Nat) (c : SessionCoins F128 shape) :
    readBits C s least limit c = (sessionChecks shape).endpoint limit c := by
  rw [readBits,wireNumber_eq,← session_tests]
  rfl

/-- The extractor sees the public challenges and raw complete frames.
The second component is absent if the peer fails to finish. -/
def recordBits {A : Type} (limit : Nat) (p : Endpoint Party Bool A)
    (c : SessionCoins F128 shape) :=
  (c, (Endpoint.runAgainst verifier prover (readBits C s least limit c) p).bind Prod.fst)

theorem recordBits_eq {A : Type} (limit : Nat) :
    recordBits (A := A) C s least limit = fun p c =>
      (c, Phase.bitReplies (sessionTurns shape 128) ((phase).frames limit) p
        (sessionDraws numberCodec 128 c)) := by
  funext p c
  rw [recordBits,readBits_eq,Phase.Checks.endpoint_eq]
  rfl

/-- Agreement on successful parses suffices for equality of decisions. -/
theorem any_parsed {T : Type} (x : Option T) (f g : T → Bool)
    (eq : ∀ m, x = some m → f m = g m) : x.any f = x.any g := by
  cases x with
  | none => rfl
  | some m => exact eq m rfl

/-- An interactive verifier already has its challenges. Parse the
delivered replies once and keep their bits for the shared path checks. -/
def checkBits (t : SessionCoins F128 shape × Option (List Message)) : Bool :=
  t.2.any fun ms => (Replies.all (Format.session wireNumber 128 wireDigest 512 shape).parse ms).any fun m =>
    replayMessages shape ms m t.1

theorem checkBits_eq (c : SessionCoins F128 shape) (ms : Option (List Message)) :
    checkBits C s least (c,ms) =
      (ms.bind (readSession numberCodec 128 digestCodec 512 shape).all).any fun m =>
        Plain.replay lagrange skip pinned packing omega sizedNode sizedLeaf 1536 low shape m c := by
  rw [checkBits,wireNumber_eq,wireDigest_eq,← Replies.session_eq]
  dsimp only
  cases ms with
  | none => rfl
  | some xs =>
    simp only [Option.any_some,Option.bind_some]
    refine any_parsed _ _ _ fun m h => ?_
    exact replayMessages_eq h c

/-- The standalone reader receives a separate challenge string. On
well-shaped challenges its verdict agrees on arbitrary reply bytes. -/
theorem checkBits_wire (c : SessionCoins F128 shape) (fit : c.Fit) (ms : Option (List Message)) :
    checkBits C s least (c,ms) =
      ms.any (verifyMessages setup s (sessionDraws wireNumber 128 c).flatten) := by
  rw [checkBits_eq,wireNumber_eq,messages_decision]
  cases ms with
  | none => rfl
  | some xs =>
    have h := readSessionCoins_back numberCodec 128 deployed_codecs.long deployed_codecs.back shape c fit
    unfold decideSession decideBy
    dsimp only [Option.any,Option.bind_some]
    rw [h]
    cases (readSession numberCodec 128 digestCodec 512 shape).all xs with
    | none => rfl
    | some m => exact Plain.flock_eq lagrange skip pinned packing omega sizedNode sizedLeaf 1536 low setup s m c

/-- The verifier can run on its own. Its inputs are public parameters
and its own challenges. It returns without asking the prover to disconnect. -/
def bitVerifier (limit : Nat) (c : SessionCoins F128 shape) : Endpoint Party Bool Bool :=
  readBits C s least limit c >>= fun ms => .done (checkBits C s least (c,ms))

/-- A stalled peer and a frame exceeding the public limit both reject. -/
def verifyBits {A : Type} (limit : Nat) (p : Endpoint Party Bool A)
    (c : SessionCoins F128 shape) : Bool :=
  (Endpoint.runAgainst verifier prover (bitVerifier C s least limit c) p).any Prod.fst

theorem verifyBits_record {A : Type} (limit : Nat) (p : Endpoint Party Bool A)
    (c : SessionCoins F128 shape) :
    verifyBits C s least limit p c = checkBits C s least (recordBits C s least limit p c) := by
  rw [verifyBits, bitVerifier, Endpoint.runAgainst_bind, recordBits]
  cases Endpoint.runAgainst verifier prover (readBits C s least limit c) p <;> rfl

/-- The decision includes parsing and authentication. No assumption on
the prover, its framing or its willingness to receive challenges. -/
theorem verifyBits_eq {A : Type} (limit : Nat) (p : Endpoint Party Bool A)
    (c : SessionCoins F128 shape) :
    verifyBits C s least limit p c =
      ((phase).exchangeBits limit p c).any fun r =>
        flock D commit setup lagrange skip pinned packing omega sizedNode sizedLeaf 1536 low s r c := by
  rw [verifyBits_record,recordBits_eq,checkBits_eq]
  simp only [Plain.flock_eq lagrange skip pinned packing omega sizedNode sizedLeaf 1536 low setup s]
  rfl

def bitStrategy {A : Type} (S : Constraints) (limit : Nat) (p : Endpoint Party Bool A) :=
  Phase.strategy (sessionTurns S 128) (Phase.messagePeer (sessionTurns S 128)
    ((sessionPhase numberCodec 128 digestCodec 512 S).frames limit) p)

theorem bitStrategy_response {A : Type} (limit : Nat) (p : Endpoint Party Bool A)
    (c : SessionCoins F128 shape) (fit : c.Fit) :
    response numberCodec 128 digestCodec 512 D commit setup s (bitStrategy shape limit p) c =
      (phase).exchangeBits limit p c := by
  let peer := Phase.messagePeer (sessionTurns shape 128) ((phase).frames limit) p
  exact (Phase.strategy_exchange (phase) peer c
    (sessionPhase_backs numberCodec 128 digestCodec 512 deployed_codecs.long deployed_codecs.back False nofun shape)
    ((sessionPhase_fits ..).mpr fit)).trans ((phase).exchangeBits_eq limit p c (.inr (session_last shape 128))).symm

/-- One message prover simulates the same bit peer for every challenge
stream. The frame budget is fixed before the experiment. -/
theorem bit_knowledge_sound {A : Type} (limit : Nat)
    (large : 22 ≤ least) (small : least ≤ 35) (narrow : blockLog C s ≤ 35)
    (ports : s.ports.length ≤ 2 ^ 10) (reruns : Nat) (positive : 0 < reruns) :
    let S := shape
    let points := draws (draws coinList (24 + S.blocksLog)) 2
    let coins := runCoins D commit setup s coinList
    let play := fun p : Endpoint Party Bool A => (phase).exchangeBits limit p
    KnowledgeSound (Statement := Unit)
      (fun _ a => Relation D RowOp.eval commit s.toCircuitStatement a) id
      (fun a c _ => (c,play a c))
      (fun _ t => t.2.any fun m =>
        Plain.replay lagrange skip pinned packing omega sizedNode sizedLeaf 1536 low S m t.1)
      UsesSeed (fun a => withinBound lagrange skip pinned packing omega sizedNode sizedLeaf 1536 low S
        (fun w l c => coinsBefore numberCodec 128 c (closeMove S 128 w (l - 1)))
        points coins reruns (play a)) := by
  intro S points coins play
  exact replay_knowledge_sound C numberCodec 128 digestCodec 512 sizedNode sizedLeaf 1536 s least
    large small narrow ports reruns positive (bitStrategy S limit) play
    (fun p c _ => bitStrategy_response C s least limit p c)

/-- Knowledge soundness for the same executable check as completeness.
The extractor parses the raw replies itself, without an oracle for typed
responses. Its running time remains unbounded. -/
theorem verifyBits_knowledge_sound {A : Type} (limit : Nat)
    (large : 22 ≤ least) (small : least ≤ 35) (narrow : blockLog C s ≤ 35)
    (ports : s.ports.length ≤ 2 ^ 10) (reruns : Nat) (positive : 0 < reruns) :
    let S := shape
    let points := draws (draws coinList (24 + S.blocksLog)) 2
    let coins := runCoins D commit setup s coinList
    KnowledgeSound (Statement := Unit)
      (fun _ a => Relation D RowOp.eval commit s.toCircuitStatement a) id
      (fun (p : Endpoint Party Bool A) c _ => recordBits C s least limit p c)
      (fun _ t => checkBits C s least t = true)
      UsesSeed (fun p => withinBound lagrange skip pinned packing omega sizedNode sizedLeaf 1536 low S
        (fun w l c => coinsBefore numberCodec 128 c (closeMove S 128 w (l - 1)))
        points coins reruns ((phase).exchangeBits limit p)) := by
  intro S points coins
  let parse := fun t : SessionCoins F128 S × Option (List Message) =>
    (t.1,t.2.bind (readSession numberCodec 128 digestCodec 512 S).all)
  have sound := bit_knowledge_sound (A := A) C s least limit large small narrow ports reruns positive
  have checked := (Plain.knowledgeSound_iff setup lagrange skip pinned packing omega sizedNode
    sizedLeaf 1536 low s _ _ _ _ _).mp sound
  rw [recordBits_eq]
  let run := fun (p : Endpoint Party Bool A) (c : SessionCoins F128 S) =>
    (c, Phase.bitReplies (sessionTurns S 128) ((phase).frames limit) p (sessionDraws numberCodec 128 c))
  refine knowledgeSound_parse run parse SessionCoins.Fit ?_
    (fun p => on_fitted C s least reruns ((phase).exchangeBits limit p)) checked
  intro p c _ _
  have h := verifyBits_eq C s least limit p c
  rw [verifyBits_record, recordBits_eq] at h
  exact iff_of_eq (congrArg (· = true) h)

end Constructions.FlockTyped.Deployed
