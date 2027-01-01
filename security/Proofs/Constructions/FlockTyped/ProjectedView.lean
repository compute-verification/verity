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

/-- The projected request and the live circuit determine the complete
replies. Even a first bit refused by the auditor belongs to a whole
offered reply. Missing salt stops the prover before its first offer. -/
def replyView (a : Witness) (tape : Message) (q : Endpoint Party Bool A) :=
  if tapeBits 1536 shape ≤ tape.length then
    offered prover verifier (programReply C s least a tape) (sessionRequest shape (zeroCoins shape)) q 0 []
  else []

/-- The message-level proof sees exactly these replies. Consecutive
challenge bits may be grouped differently by the two implementations. -/
theorem replyView_eq (a : Witness) (tape : Message) (q : Endpoint Party Bool A) :
    replyView C s least a tape q = sentValues prover (messageView C s least a tape q) := by
  rw [replyView,messageView]
  split
  · rename_i enough
    let reply := fun (i : Nat) (bs : Message) =>
      (sessionMessages numberCodec 128 digestCodec 512 shape
        (session D commit setup (encode C · least) lagrange skip pinned packing omega
          sizedNode sizedLeaf 1536 low s a tape (completeCoins numberCodec 128 shape bs)))[i]?
    refine Eq.trans (offered_congr prover verifier verifier_ne_prover.symm (g := reply) _ _ _ _ ?_) ?_
    · intro rs ys _ len
      apply programReply_eq C s least a tape enough
      rw [List.nil_append,len]
      exact (challengeTape_prefix shape (zeroCoins shape) rs).length_le
    rw [← offered_fragment,sessionRequest_eq shape _ (zeroCoins_fit shape),offered_fragment]
    exact Phase.offered_request reply (sessionTurns shape 128) _ _ [] [] 0 q
      (sessionDraws_widths numberCodec 128 deployed_codecs.long deployed_codecs.back shape
        (zeroCoins shape) (zeroCoins_fit shape)) (fun _ => rfl)
  · rfl

/-- The same public request drives the live prover and the simulator.
Only the source of the replies changes. -/
def replayLog (q : Endpoint Party Bool A) (answers : List Message) :=
  let request := sessionRequest shape (zeroCoins shape)
  (connect prover verifier (answerTo verifier (fun i _ => answers[i]?) request 0 []) q).1

theorem replayLog_eq (q : Endpoint Party Bool A) (log : List (Party × Message)) :
    replayLog C s least q (sentValues prover log) = Phase.bitView (phase).turns q log := by
  unfold replayLog
  dsimp only
  rw [session_answers]
  rfl

theorem compiled_log (a : Witness) (tape : List Bool) (q : Endpoint Party Bool A) :
    (connect prover verifier (compiledProver C s least a tape) q).1 =
      replayLog C s least q (replyView C s least a tape q) := by
  rw [compiledProver,replyView]
  split
  · exact connect_offered prover verifier _ _ _ _ _
  · cases q <;> rfl

/-- All interrupted runs with the same auditor and prover randomness. -/
def interruptedView (a : Witness) (salt : Message) (q : Endpoint Party Bool A) :=
  interruptions verifier (peers verifier_ne_prover.symm (compiledProver C s least a salt) q)

/-- One message transcript recovers every permitted prefix and the
auditor's full state there, even halfway through either party's message. -/
theorem compiled_prefix {T : Type} (q : T → Endpoint Party Bool A)
    (a : Witness) (salt : Message) (t : T) :
    replayView prover verifier (replayLog C s least) q (t,replyView C s least a salt (q t)) =
      (t,interruptedView C s least a salt (q t)) :=
  replayView_of_log prover verifier
    (peers_idle verifier_ne_prover.symm (compiledProver C s least a salt) (q t))
    (replayLog C s least) q t _ rfl (compiled_log C s least a salt (q t)).symm

/-- Conditional simulation for a family of statements. The auditor may
carry prior state in T. Charge replay to the simulator, and require the
comparison of distributions to survive that same public operation. -/
theorem argument_simulated {Public Auditor Ω T : Type}
    (statement : Public → DecidedStatement D commit)
    (supported : Public → Witness → Prop)
    (real : Auditor → Public → Witness → PMF Ω)
    (salt : Public → Ω → Message) (tape : Auditor → Public → Ω → T)
    (q : Auditor → Public → T → Endpoint Party Bool A)
    (efficient : (Public → PMF (T × List Message)) → Prop)
    (close : PMF (T × List Message) → PMF (T × List Message) → Prop)
    (cost : (Public → PMF (T × Interruptions Party Bool A)) → Prop)
    (compareView : PMF (T × Interruptions Party Bool A) → PMF (T × Interruptions Party Bool A) → Prop)
    (cheap : ∀ y sim, efficient sim → cost fun x =>
      (sim x).map (replayView prover verifier (replayLog C (statement x) least) (q y x)))
    (stable : ∀ y x p r, close p r →
      let f := replayView prover verifier (replayLog C (statement x) least) (q y x)
      compareView (p.map f) (r.map f))
    (messages : Simulated (fun y x a => (real y x a).map fun ω =>
      let t := tape y x ω
      (t,replyView C (statement x) least a (salt x ω) (q y x t))) supported efficient close) :
    Simulated (fun y x a => (real y x a).map fun ω =>
      let t := tape y x ω
      (t,interruptedView C (statement x) least a (salt x ω) (q y x t))) supported cost compareView := by
  refine messages.execution
    (fun y x p => p.map (replayView prover verifier (replayLog C (statement x) least) (q y x))) ?_ stable cheap
  intro y x a _
  simp only [PMF.map_comp,Function.comp_def,compiled_prefix]

/-- Any joint simulator for the tape and complete replies transfers
with the same error to all interruptions simultaneously. This does not
assert that Flock has such a simulator. -/
theorem compiled_prefix_private {Ω T : Type} (supported : Witness → Prop)
    (real : Witness → PMF Ω) (salt : Ω → List Bool)
    (q : T → Endpoint Party Bool A) (tape : Ω → T)
    {sim : PMF (T × List Message)} {ε : ℝ≥0∞}
    (close : ∀ a, supported a → StatClose ε ((real a).map fun ω =>
      (tape ω, replyView C s least a (salt ω) (q (tape ω)))) sim) :
    ∃ view : PMF (T × Interruptions Party Bool A),
      ∀ a, supported a → StatClose ε ((real a).map fun ω =>
        (tape ω, interruptedView C s least a (salt ω) (q (tape ω)))) view := by
  refine ⟨sim.map (replayView prover verifier (replayLog C s least) q),?_⟩
  intro a ha
  have h := (close a ha).map (replayView prover verifier (replayLog C s least) q)
  rw [PMF.map_comp] at h
  simp only [Function.comp_def,compiled_prefix] at h
  exact h

/-- Each rerun exposes only the verifier challenges and the delivered bits
with their senders. Replay of the public endpoint recovers the same
frames, even on refusal. The verifier may finish before its peer.
The extractor is still unbounded in time. -/
theorem delivered_knowledge_sound {A : Type} (limit : Nat)
    (large : 22 ≤ least) (small : least ≤ 35) (narrow : blockLog C s ≤ 35)
    (ports : s.ports.length ≤ 2 ^ 10) (reruns : Nat) (positive : 0 < reruns) :
    KnowledgeSound (Statement := Unit)
      (fun _ a => Relation D RowOp.eval commit s.toCircuitStatement a) id
      (fun (p : Endpoint Party Bool A) c _ =>
        (c,(connect verifier prover (projectedVerifier C s least limit c) p).1))
      (fun _ t => localResult verifier prover (projectedVerifier C s least limit t.1) t.2 = some true)
      UsesSeed (projectedBound (A := A) C s least limit reruns) := by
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
