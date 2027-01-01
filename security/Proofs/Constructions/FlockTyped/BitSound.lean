module

public import Proofs.Constructions.FlockTyped.BitChannel
public import Proofs.Constructions.FlockTyped.FrontEndpoint
public import Proofs.Constructions.FlockTyped.DeployedEndpoint
public import Proofs.Constructions.FlockTyped.WireReplay
public import Proofs.Constructions.FlockTyped.DeployedCodecs
public import Proofs.Constructions.FlockTyped.ReadOn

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

theorem session_last (S : Constraints) (bits : Nat) : ∃ pre, sessionTurns S bits = pre ++ [.send] :=
  twicePhase_last ..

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

/-- Projection determines the front and lane traffic. The framing
circuits still decide where each variable-length reply ends. -/
def projectedVerifier (limit : Nat) (c : SessionCoins F128 shape) : Endpoint Party Bool Bool :=
  projectedSession shape limit c >>= fun ms => .done (checkBits C s least (c,ms))

def projectedReplies {A : Type} (limit : Nat) (p : Endpoint Party Bool A)
    (c : SessionCoins F128 shape) :=
  (Endpoint.runAgainst verifier prover (projectedSession shape limit c) p).bind Prod.fst

theorem projectedReplies_eq {A : Type} (limit : Nat)
    (p : Endpoint Party Bool A) (c : SessionCoins F128 shape) (fit : c.Fit) :
    projectedReplies C s least limit p c =
      Phase.bitReplies (phase).turns ((phase).frames limit) p ((phase).draws c) := by
  rw [projectedReplies,← session_endpoint _ _ c fit]
  rfl

theorem projectedVerifier_record {A : Type} (limit : Nat) (p : Endpoint Party Bool A)
    (c : SessionCoins F128 shape) :
    (Endpoint.runAgainst verifier prover (projectedVerifier C s least limit c) p).any Prod.fst =
      checkBits C s least (c,projectedReplies C s least limit p c) := by
  rw [projectedVerifier,Endpoint.runAgainst_bind,projectedReplies]
  cases Endpoint.runAgainst verifier prover (projectedSession shape limit c) p <;> rfl

/-- Parse the frames delivered by projection, consuming the full list. -/
def projectedExchange {A : Type} (limit : Nat) (p : Endpoint Party Bool A)
    (c : SessionCoins F128 shape) :=
  (projectedReplies C s least limit p c).bind
    (Replies.all (Format.session numberCodec 128 digestCodec 512 shape).parse)

/-- Replay is exact before introducing any tables or cryptographic assumptions. -/
theorem projectedVerifier_replay {A : Type} (limit : Nat)
    (p : Endpoint Party Bool A) (c : SessionCoins F128 shape) :
    (Endpoint.runAgainst verifier prover (projectedVerifier C s least limit c) p).any Prod.fst =
      (projectedExchange C s least limit p c).any fun m =>
        Plain.replay lagrange skip pinned packing omega sizedNode sizedLeaf 1536 low shape m c := by
  rw [projectedVerifier_record,checkBits_eq,Replies.session_eq,projectedExchange]

def bitStrategy {A : Type} (S : Constraints) (limit : Nat) (p : Endpoint Party Bool A) :=
  (sessionPhase numberCodec 128 digestCodec 512 S).bitStrategy limit p

theorem bitStrategy_response {A : Type} (limit : Nat) (p : Endpoint Party Bool A)
    (c : SessionCoins F128 shape) (fit : c.Fit) :
    response numberCodec 128 digestCodec 512 D commit setup s (bitStrategy shape limit p) c =
      projectedExchange C s least limit p c := by
  rw [projectedExchange,projectedReplies_eq C s least limit p c fit,← Replies.session_eq]
  exact (phase).bitStrategy_exchange limit p c (.inr (session_last shape 128))
    (sessionPhase_backs numberCodec 128 digestCodec 512 deployed_codecs.long deployed_codecs.back False nofun shape)
    ((sessionPhase_fits ..).mpr fit)

/-- The same four error terms for all representations of a projected exchange. -/
def projectedBound {A : Type} (limit reruns : Nat) (p : Endpoint Party Bool A) :=
  let S := shape
  withinBound lagrange skip pinned packing omega sizedNode sizedLeaf 1536 low S
    (fun w l c => coinsBefore numberCodec 128 c (closeMove S 128 w (l - 1)))
    (draws (draws coinList (24 + S.blocksLog)) 2) (runCoins D commit setup s coinList)
    reruns (projectedExchange C s least limit p)

theorem projectedBound.onSupport {A : Type} (limit reruns : Nat) (p : Endpoint Party Bool A)
    (x : Unit) (bad bad' : SessionCoins F128 shape × List (SessionCoins F128 shape) → Prop) :
    let S := shape
    let runs := sessions (draws (draws coinList (24 + S.blocksLog)) 2) (runCoins D commit setup s coinList)
    (∀ r : SessionCoins F128 S × List (SessionCoins F128 S), r.1 ∈ runs → (∀ c ∈ r.2, c ∈ runs) → (bad r ↔ bad' r)) →
    projectedBound C s least limit reruns p x bad → projectedBound C s least limit reruns p x bad' := by
  intro S runs events
  exact withinBound_onSupport lagrange skip pinned packing omega sizedNode sizedLeaf 1536 low S
    (fun w l c => coinsBefore numberCodec 128 c (closeMove S 128 w (l - 1)))
    (draws (draws coinList (24 + S.blocksLog)) 2) (runCoins D commit setup s coinList)
    reruns (projectedExchange C s least limit p) _ x bad bad' (fun _ _ => rfl) events

/-- One extractor for all bit peers. Each rerun returns precisely the
challenges and the raw frames delivered to the projected check. The four
error terms are evaluated on these same runs. -/
theorem projected_knowledge_sound {A : Type} (limit : Nat)
    (large : 22 ≤ least) (small : least ≤ 35) (narrow : blockLog C s ≤ 35)
    (ports : s.ports.length ≤ 2 ^ 10) (reruns : Nat) (positive : 0 < reruns) :
    KnowledgeSound (Statement := Unit)
      (fun _ a => Relation D RowOp.eval commit s.toCircuitStatement a) id
      (fun p c _ => (c,projectedReplies C s least limit p c))
      (fun _ t => checkBits C s least t = true)
      UsesSeed (projectedBound (A := A) C s least limit reruns) := by
  let parse := fun t : SessionCoins F128 shape × Option (List Message) =>
    (t.1,t.2.bind (Replies.all (Format.session numberCodec 128 digestCodec 512 shape).parse))
  have sound := replay_knowledge_sound C numberCodec 128 digestCodec 512 sizedNode sizedLeaf 1536 s least
    large small narrow ports reruns positive (bitStrategy (A := A) shape limit)
    (projectedExchange C s least limit) (fun p c _ => bitStrategy_response C s least limit p c)
  refine KnowledgeSound.execution id parse (fun _ _ _ => rfl) ?_ (fun _ uses => uses.comap parse) sound
  intro p c _
  rw [checkBits_eq, Replies.session_eq]
  rfl

end Constructions.FlockTyped.Deployed
