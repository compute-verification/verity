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

/-- Run the bit channel, then check the raw frames using the executable
verifier. A stalled peer and a frame exceeding the public limit both reject. -/
def verifyBits {A : Type} (limit : Nat) (p : Endpoint Party Bool A)
    (c : SessionCoins F128 shape) : Bool :=
  let ds := sessionDraws numberCodec 128 c
  (Phase.bitReplies (sessionTurns shape 128) ((phase).frames limit) p ds).any
    (verifyMessages setup s ds.flatten)

/-- The decision includes parsing and authentication. No assumption on
the prover, its framing or its willingness to receive challenges. -/
theorem verifyBits_eq {A : Type} (limit : Nat) (p : Endpoint Party Bool A)
    (c : SessionCoins F128 shape) (fit : c.Fit) :
    verifyBits C s least limit p c =
      ((phase).exchangeBits limit p c).any fun r =>
        flock D commit setup lagrange skip pinned packing omega sizedNode sizedLeaf 1536 low s r c := by
  let ds := sessionDraws numberCodec 128 c
  let ms := Phase.bitReplies (sessionTurns shape 128) ((phase).frames limit) p ds
  change ms.any (verifyMessages setup s ds.flatten) =
    (ms.bind (readSession numberCodec 128 digestCodec 512 shape).all).any _
  rw [messages_decision]
  cases ms with
  | none => rfl
  | some xs =>
    have h := readSessionCoins_back numberCodec 128 deployed_codecs.long deployed_codecs.back shape c fit
    unfold decideSession decideBy
    dsimp only [ds,Option.any,Option.bind_some]
    rw [h]
    cases (readSession numberCodec 128 digestCodec 512 shape).all xs <;> rfl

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
  let peer := Phase.messagePeer (sessionTurns S 128) ((phase).frames limit) (A := A)
  refine replay_knowledge_sound C numberCodec 128 digestCodec 512 sizedNode sizedLeaf 1536 s least
    large small narrow ports reruns positive (fun p => Phase.strategy (sessionTurns S 128) (peer p)) play ?_
  intro p c _ fit
  exact (Phase.strategy_exchange (phase) (peer p) c
    (sessionPhase_backs numberCodec 128 digestCodec 512 deployed_codecs.long deployed_codecs.back False nofun S)
    ((sessionPhase_fits ..).mpr fit)).trans ((phase).exchangeBits_eq limit p c (.inr (session_last S 128))).symm

end Constructions.FlockTyped.Deployed
