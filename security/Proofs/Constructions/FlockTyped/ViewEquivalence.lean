module
public import Proofs.Constructions.FlockTyped.BufferedView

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

local notation "sizes" => Frame.replyBits 128 512 1536 shape

/-- For this same adaptive auditor it suffices, and is necessary, to
simulate its tape, the number of challenge bits delivered, and the exact
reply bits delivered. No size bounds or complete frames are required. -/
theorem compiled_deliveries_private_iff {Ω T : Type}
    (supported : Witness → Prop) (real : Witness → PMF Ω)
    (salt : Ω → List Bool) (tape : Ω → T) (q : T → Endpoint Party Bool A) (ε : ℝ≥0∞) :
    (∃ sim : PMF (T × Interruptions A),
      ∀ a, supported a → StatClose ε ((real a).map fun ω =>
        (tape ω,interruptedView C s least a (salt ω) (q (tape ω)))) sim) ↔
    (∃ sim : PMF (T × Nat × List Bool), ∀ a, supported a → StatClose ε ((real a).map fun ω =>
      (tape ω,compactLog prover verifier
        (connect prover verifier (compiledProver C s least a (salt ω)) (q (tape ω))).1)) sim) := by
  let ps := fun a ω => Phase.peers (compiledProver C s least a (salt ω)) (q (tape ω))
  exact compact_private_iff prover verifier supported real ps q tape
    (fun _ _ => rfl) (fun _ _ => Phase.peers_idle _ _) ε

private theorem connect_peers {α β : Type} (p : Endpoint Party Bool α) (q : Endpoint Party Bool β) :
    (connect prover verifier (Phase.peers p q prover) (Phase.peers p q verifier)).1 =
      (connect prover verifier p q).1 := rfl

private theorem replies_of_messages {Ω T : Type} (supported : Witness → Prop)
    (real : Witness → PMF Ω) (salt : Ω → List Bool) (tape : Ω → T) (ε : ℝ≥0∞)
    (q : T → Endpoint Party Bool A) {sim : PMF (T × List (Party × Message))}
    (close : ∀ a, supported a → StatClose ε ((real a).map fun ω =>
      (tape ω,messageView C s least a (salt ω) (q (tape ω)))) sim) :
    ∃ replies : PMF (T × List Message), ∀ a, supported a → StatClose ε ((real a).map fun ω =>
      (tape ω,replyView C s least a (salt ω) (q (tape ω)))) replies := by
  let read := fun z : T × List (Party × Message) => (z.1,sentValues prover z.2)
  refine ⟨sim.map read,fun a ha => ?_⟩
  have h := (close a ha).map read
  rw [PMF.map_comp] at h
  exact h

/-- Statistical simulation for all adaptive auditors is invariant under
framing, including joint observations of all interruptions and residual
auditor states. The reverse direction changes the auditor. For a fixed
auditor its unread suffix need not be recoverable. The simulator may
depend on the public statement and auditor but is common to all
supported openings. This equivalence does not supply a ZK simulator. -/
theorem compiled_private_iff (lo : 22 ≤ (shape).m) (hi : (shape).m ≤ 35)
    {Ω T : Type} (supported : Witness → Prop) (real : Witness → PMF Ω)
    (salt : Ω → List Bool) (tape : Ω → T) (ε : ℝ≥0∞) :
    (∀ (A : Type) (q : T → Endpoint Party Bool A),
      ∃ sim : PMF (T × Interruptions A),
        ∀ a, supported a → StatClose ε ((real a).map fun ω =>
          (tape ω, interruptedView C s least a (salt ω) (q (tape ω)))) sim) ↔
    (∀ (A : Type) (q : T → Endpoint Party Bool A),
      ∃ sim : PMF (T × List (Party × Message)), ∀ a, supported a →
        StatClose ε ((real a).map fun ω =>
          (tape ω,messageView C s least a (salt ω) (q (tape ω)))) sim) := by
  constructor
  · intro all B q
    let b := fun t => buffering C s least (q t)
    let ps := fun a ω => Phase.peers (compiledProver C s least a (salt ω)) (b (tape ω))
    obtain ⟨sim,close⟩ := (prefixes_private_iff prover verifier supported real ps b tape
      (fun _ _ => rfl) (fun _ _ => Phase.peers_idle _ _) ε).mp (all _ b)
    let read := fun (x : T × List (Party × Bool)) =>
      (x.1,Phase.rebuild (Phase.messageAuditor (phase).turns (q x.1)) sizes (Phase.payload x.2))
    refine ⟨sim.map read,fun a ha => ?_⟩
    have h := (close a ha).map read
    rw [PMF.map_comp] at h
    simp only [Function.comp_def,read,ps,connect_peers,b,buffered_view C s least lo hi] at h
    exact h
  · intro all B q
    obtain ⟨_,close⟩ := all B q
    obtain ⟨_,answers⟩ := replies_of_messages C s least supported real salt tape ε q close
    exact compiled_prefix_private C s least supported real salt q tape answers

/-- Across all adaptive auditors it suffices, and is necessary, to simulate
their prior state and the complete prover replies. Challenge bits need
no independent simulation. The reverse implication uses a buffering auditor. -/
theorem compiled_replies_private_iff (lo : 22 ≤ (shape).m) (hi : (shape).m ≤ 35)
    {Ω T : Type} (supported : Witness → Prop) (real : Witness → PMF Ω)
    (salt : Ω → List Bool) (tape : Ω → T) (ε : ℝ≥0∞) :
    (∀ (A : Type) (q : T → Endpoint Party Bool A),
      ∃ sim : PMF (T × Interruptions A),
        ∀ a, supported a → StatClose ε ((real a).map fun ω =>
          (tape ω, interruptedView C s least a (salt ω) (q (tape ω)))) sim) ↔
    (∀ (A : Type) (q : T → Endpoint Party Bool A),
      ∃ sim : PMF (T × List Message), ∀ a, supported a →
        StatClose ε ((real a).map fun ω =>
          (tape ω,replyView C s least a (salt ω) (q (tape ω)))) sim) := by
  constructor
  · intro all B q
    obtain ⟨_,close⟩ := (compiled_private_iff C s least lo hi supported real salt tape ε).mp all B q
    exact replies_of_messages C s least supported real salt tape ε q close
  · intro all B q
    obtain ⟨_,close⟩ := all B q
    exact compiled_prefix_private C s least supported real salt q tape close

end Constructions.FlockTyped.Deployed
