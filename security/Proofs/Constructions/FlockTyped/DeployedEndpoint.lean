module

public import Proofs.Constructions.FlockTyped.DeployedKnowledgeSound
public import Proofs.Constructions.FlockTyped.Replay
public import Proofs.Constructions.FlockTyped.Channel

/-! At the deployed parameters the prover can be a network endpoint. Only the runs in the draw list
need to match the protocol, including the extractor's reruns. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Verity.Security Rounds Rounds.Execution Common
open _root_.Flock (F128)

local notation "circuitOf" => Constructions.FlockTyped.constraints

variable {D : CircuitDescription RowOp} {blindBits width : ℕ}
    {commit : Commitment (Bits blindBits) width} (C : CommitmentCircuit commit)
    (coin : Codec F128) (numberBits : Nat) {Digest : Type} [DecidableEq Digest]
    (digest : Codec Digest) (digestBits : Nat) (node : Digest → Digest → Digest)
    (leaf : List Word → List Bool → Digest) (saltBits : Nat)
    (s : DecidedStatement D commit) (least : Nat) (large : 22 ≤ least) (small : least ≤ 35)
    (narrow : blockLog C s ≤ 35) (ports : s.ports.length ≤ 2 ^ 10) (reruns : Nat) (positive : 0 < reruns)

include large small narrow ports positive

/-- Same relation, exact reruns and four error terms as
`knowledge_sound_deployed`. For a packet trace use `Network.replay` on
completed turns and `Network.stopped` for an unavailable reply. -/
theorem replay_knowledge_sound {P Key : Type} [DecidableEq Key] (strategy : P → Strategy)
    (play : P → Run (E := F128) (Digest := Digest) (circuitOf C s least))
    (history : Fin 2 → Nat → SessionCoins F128 (circuitOf C s least) → Key) :
    let S := circuitOf C s least
    let points := draws (draws coinList (24 + S.blocksLog)) 2
    let coins := runCoins D commit (circuitOf C · least) s coinList
    (∀ (w : Fin 2) l, 0 < l → l < (schedule S.m).length → ∀ c d : SessionCoins F128 S, c.Fit → d.Fit →
      (coinsBefore coin numberBits c (closeMove S numberBits w (l - 1)) =
       coinsBefore coin numberBits d (closeMove S numberBits w (l - 1)) ↔ history w l c = history w l d)) →
    (∀ a, ∀ c ∈ sessions points coins, c.Fit →
      response coin numberBits digest digestBits D commit (circuitOf C · least) s (strategy a) c = play a c) →
    KnowledgeSound (Statement := Unit)
      (fun _ a => Relation D RowOp.eval commit s.toCircuitStatement a) id
      (fun a c _ => ((c,play a c) : RunTranscript (E := F128) (Digest := Digest) S))
      (fun _ t => t.2.any fun m =>
        Plain.replay lagrange skip pinned packing omega node leaf saltBits low S m t.1)
      (UsesDecoder fun _ => recoverOpening C node leaf saltBits s least) (fun a => withinBound node leaf saltBits low S
        history points coins reruns (play a)) := by
  intro S points coins agree recorded
  have fits : ∀ r ∈ coins, r.opening.Fit S := fit_repetitionProduct _ _ _
  apply (Plain.knowledgeSound_iff (circuitOf C · least) lagrange skip pinned packing omega node leaf
    saltBits low s _ _ _ _ _).mpr
  have valid (c) (hc : c ∈ sessions points coins) : c.Fit :=
    ⟨fits _ (sessions_rep hc 0),fits _ (sessions_rep hc 1)⟩
  have same (p : P) (c) (hc : c ∈ sessions points coins) := recorded p c hc (valid c hc)
  refine KnowledgeSound.replay (· ∈ sessions points coins) strategy ?_ ?_
    (knowledge_sound_deployed C coin numberBits digest digestBits node leaf saltBits s least
      large small narrow ports reruns positive)
  · exact fun p c _ hc => congrArg (c,·) (same p c hc).symm
  · intro p x bad bad' events
    exact withinBound_onSupport node leaf saltBits low S
      (fun w l c => coinsBefore coin numberBits c (closeMove S numberBits w (l - 1)))
      history points coins reruns _ _ x bad bad'
      (fun w l pos hl c hc d hd => agree w l pos hl c d (valid c hc) (valid d hd)) (same p) events

/-- On the whole-message channel no scheduling hypothesis on the prover
is necessary. A peer can be any Core endpoint fixed before the challenges.
The verifier's field codec must transmit and recover each challenge.
The total cost of extraction remains unbounded. -/
theorem endpoint_knowledge_sound {A : Type}
    (long : ∀ x, (coin.encode x).length = numberBits)
    (back : ∀ x, coin.decode (coin.encode x) = some x) :
    let S := circuitOf C s least
    let points := draws (draws coinList (24 + S.blocksLog)) 2
    let coins := runCoins D commit (circuitOf C · least) s coinList
    let play := fun p : Endpoint Party Message A => (sessionPhase coin numberBits digest digestBits S).exchange p
    KnowledgeSound (Statement := Unit)
      (fun _ a => Relation D RowOp.eval commit s.toCircuitStatement a) id
      (fun a c _ => ((c,play a c) : RunTranscript (E := F128) (Digest := Digest) S))
      (fun _ t => t.2.any fun m =>
        Plain.replay lagrange skip pinned packing omega node leaf saltBits low S m t.1)
      (UsesDecoder fun _ => recoverOpening C node leaf saltBits s least) (fun a => withinBound node leaf saltBits low S
        (fun w l c => coinsBefore coin numberBits c (closeMove S numberBits w (l - 1)))
        points coins reruns (play a)) := by
  intro S points coins play
  refine replay_knowledge_sound C coin numberBits digest digestBits node leaf saltBits s least
    large small narrow ports reruns positive (Phase.strategy (sessionTurns S numberBits)) play
    (fun w l c => coinsBefore coin numberBits c (closeMove S numberBits w (l - 1)))
    (fun _ _ _ _ _ _ _ _ => Iff.rfl) ?_
  intro p c _ fit
  exact Phase.strategy_exchange (sessionPhase coin numberBits digest digestBits S) p c
    (sessionPhase_backs coin numberBits digest digestBits long back S)
    ((sessionPhase_fits ..).mpr fit)

end Constructions.FlockTyped.Deployed
