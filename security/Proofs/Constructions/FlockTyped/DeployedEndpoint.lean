module

public import Proofs.Constructions.FlockTyped.DeployedKnowledgeSound
public import Proofs.Constructions.FlockTyped.EndpointSound
public import Proofs.Constructions.FlockTyped.Replay

/-! At the deployed parameters the verifier can reload its circuits and
the prover can be a network endpoint. Only the runs in the draw list
need to match the protocol, including the extractor's reruns. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Verity.Security Rounds Rounds.Execution Common
open _root_.Flock (F128)

local notation "circuitOf" => Constructions.FlockTyped.constraints

/-- Same relation, seed dependence and four error terms as
`knowledge_sound_deployed`. The premise concerns communication only.
The extractor still searches all tables. -/
theorem endpoint_knowledge_sound {D : CircuitDescription RowOp} {blindBits width : ℕ}
    {commit : Commitment (Bits blindBits) width} (C : CommitmentCircuit commit)
    (coin : Codec F128) (numberBits : Nat) {Digest : Type} [DecidableEq Digest]
    (digest : Codec Digest) (digestBits : Nat) (node : Digest → Digest → Digest)
    (leaf : List Word → List Bool → Digest) (saltBits : Nat)
    (s : DecidedStatement D commit) (least : Nat) (large : 22 ≤ least) (small : least ≤ 35)
    (narrow : blockLog C s ≤ 35) (ports : s.ports.length ≤ 2 ^ 10) (reruns : Nat) (positive : 0 < reruns)
    {L V P : Type} [DecidableEq L] {A : L → Type} (p : L) (inputs : List Message → List V)
    (read : Nat → List (L × V) → Option Message) (start : P → Endpoint L V (A p))
    (play : P → Run (E := F128) (Digest := Digest) (circuitOf C s least)) :
    let S := circuitOf C s least
    let points := draws (draws coinList (24 + S.blocksLog)) 2
    let coins := runCoins D commit (circuitOf C · least) s coinList
    (∀ a, ∀ c ∈ sessions points coins, c.Fit →
      Network.Records (A := A) p (sessionTurns S numberBits) inputs read
        (readSession coin numberBits digest digestBits S) (start a) (sessionDraws coin numberBits c) (play a c)) →
    KnowledgeSound (Statement := Unit)
      (fun _ a => Relation D RowOp.eval commit s.toCircuitStatement a) id
      (fun a c _ => ((c,play a c) : RunTranscript (E := F128) (Digest := Digest) S))
      (fun _ t => t.2.any fun m =>
        (Plain.replay lagrange skip pinned packing omega node leaf saltBits low S m t.1).getD false)
      UsesSeed (fun a => withinBound lagrange skip pinned packing omega node leaf saltBits low S
        (fun w l c => coinsBefore coin numberBits c (closeMove S numberBits w (l - 1)))
        points coins reruns (play a)) := by
  intro S points coins recorded
  have fits : ∀ r ∈ coins, r.opening.Fit S := fit_repetitionProduct _ _ _
  apply (Plain.knowledgeSound_iff (circuitOf C · least) lagrange skip pinned packing omega node leaf
    saltBits low s _ _ _ _ _).mpr
  refine Network.sessionKnowledgeSound lagrange skip pinned packing omega node leaf saltBits low
    (A := A) p inputs read coin numberBits digest digestBits D commit (circuitOf C · least) s
    points coins reruns start play ?_ _ _ ?_
  · exact fun a c hc => recorded a c hc ⟨fits _ (sessions_rep hc 0),fits _ (sessions_rep hc 1)⟩
  · exact knowledge_sound_deployed C coin numberBits digest digestBits node leaf saltBits s least
      large small narrow ports reruns positive

end Constructions.FlockTyped.Deployed
