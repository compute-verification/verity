module
public import security.Proofs.Argument
public import Proofs.Constructions.EndpointView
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

open Endpoint Game
open scoped ENNReal
variable {A : Type}
local notation "Witness" => Opening D (Blind := Bits blindBits)

/-- Run the auditor behind a message interface. A short salt tape
terminates the prover before any transmission. -/
def messageView (a : Witness) (tape : List Bool) (q : Endpoint Party Bool A) :=
  if tapeBits 1536 shape ≤ tape.length then
    let reply := honestReply numberCodec 128 digestCodec 512 D commit setup (encode C · least)
      lagrange skip pinned packing omega sizedNode sizedLeaf 1536 low s a tape
    (connect prover verifier ((phase).peer reply) (Phase.messageAuditor (phase).turns q)).1
  else []

theorem compiled_log (a : Witness) (tape : List Bool) (q : Endpoint Party Bool A) :
    (connect prover verifier (compiledProver C s least a tape) q).1 =
      Phase.bitView (phase).turns q (messageView C s least a tape q) := by
  unfold messageView
  split
  · rename_i enough
    rw [compiledProver_eq C s least a tape enough]
    unfold honestBits Phase.peer
    exact Phase.bitView_eq _ _ _ _ _
  · rename_i short
    rw [compiledProver,ite_eq_right short]
    cases q <;> rfl

/-- One message transcript recovers every permitted prefix and the
auditor's full state there, even halfway through either party's message. -/
theorem compiled_prefix (a : Witness) (tape : List Bool) (q : Endpoint Party Bool A)
    (ss : List Party) (guard : Delivery Party Bool → Bool) :
    replayPair prover verifier q ss guard
      (Phase.bitView (phase).turns q (messageView C s least a tape q)) =
      let r := executePrefix (Phase.peers (compiledProver C s least a tape) q) ss guard
      (r.1,some (r.2 verifier)) := by
  rw [← compiled_log]
  exact replayPair_eq (a := prover) (b := verifier)
    (Phase.peers_idle (compiledProver C s least a tape) q) ss guard

/-- Any joint simulator for the tape and whole-message view transfers
with the same error to all interruptions simultaneously. This does not
assert that Flock has such a simulator. -/
theorem compiled_prefix_private {Ω T : Type} (supported : Witness → Prop)
    (real : Witness → PMF Ω) (salt : Ω → List Bool)
    (q : T → Endpoint Party Bool A) (tape : Ω → T)
    {sim : PMF (T × List (Party × Message))} {ε : ℝ≥0∞}
    (close : ∀ a, supported a → StatClose ε ((real a).map fun ω =>
      (tape ω, messageView C s least a (salt ω) (q (tape ω)))) sim) :
    ∃ view : PMF (T × (List Party → (Delivery Party Bool → Bool) →
        List (Delivery Party Bool) × Option (Endpoint Party Bool A))),
      ∀ a, supported a → StatClose ε ((real a).map fun ω =>
        (tape ω, fun ss guard =>
          let r := executePrefix (Phase.peers (compiledProver C s least a (salt ω)) (q (tape ω))) ss guard
          (r.1,some (r.2 verifier)))) view := by
  let ps := fun a ω => Phase.peers (compiledProver C s least a (salt ω)) (q (tape ω))
  refine (prefixes_private_iff prover verifier supported real ps q tape
    (fun _ _ => rfl) (fun _ _ => Phase.peers_idle _ _) ε).mpr ?_
  let project := fun (x : T × List (Party × Message)) =>
    (x.1,Phase.bitView (phase).turns (q x.1) x.2)
  refine ⟨sim.map project,?_⟩
  intro a ha
  have h := (close a ha).map project
  rw [PMF.map_comp] at h
  simp only [Function.comp_def,project,← compiled_log] at h
  exact h

/-- Each rerun exposes only the verifier challenges and the delivered bits
with their senders. Replay of the public endpoint recovers the same
frames, even on refusal. The verifier may finish before its peer.
The extractor is still unbounded in time. -/
theorem delivered_knowledge_sound {A : Type} (limit : Nat)
    (large : 22 ≤ least) (small : least ≤ 35) (narrow : blockLog C s ≤ 35)
    (ports : s.ports.length ≤ 2 ^ 10) (reruns : Nat) (positive : 0 < reruns) :
    let S := shape
    let points := draws (draws coinList (24 + S.blocksLog)) 2
    let coins := runCoins D commit setup s coinList
    let play := projectedReplies (A := A) C s least limit
    KnowledgeSound (Statement := Unit)
      (fun _ a => Relation D RowOp.eval commit s.toCircuitStatement a) id
      (fun (p : Endpoint Party Bool A) c _ =>
        (c,(connect verifier prover (projectedVerifier C s least limit c) p).1))
      (fun _ t => localResult verifier prover (projectedVerifier C s least limit t.1) t.2 = some true)
      UsesSeed (fun p => withinBound lagrange skip pinned packing omega sizedNode sizedLeaf 1536 low S
        (fun w l c => coinsBefore numberCodec 128 c (closeMove S 128 w (l - 1)))
        points coins reruns (fun c => (play p c).bind (phase).reply.all)) := by
  intro S points coins play
  let read := fun t : SessionCoins F128 shape × List (Party × Bool) =>
    (t.1,(localResult verifier prover (projectedSession shape limit t.1) t.2).join)
  refine KnowledgeSound.execution id read ?_ ?_ ?_
    (projected_knowledge_sound (A := A) C s least limit large small narrow ports reruns positive)
  · intro p c x
    dsimp only [read,projectedVerifier,id,projectedReplies]
    rw [connect_return_log,localResult_connect]
    cases runAgainst verifier prover (projectedSession shape limit c) p <;> rfl
  · intro p c x
    dsimp only [id]
    rw [localResult_connect,← projectedVerifier_record]
    cases runAgainst verifier prover (projectedVerifier C s least limit c) p with
    | none => simp
    | some r => simp
  · intro E uses x seed f g agree
    rw [Extractor.extract_comap,Extractor.extract_comap]
    exact uses x seed _ _ fun c hc => congrArg read (agree c hc)

end Constructions.FlockTyped.Deployed
