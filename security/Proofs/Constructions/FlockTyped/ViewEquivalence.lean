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
    (∃ sim : PMF (T × Interruptions Party Bool A),
      ∀ a, supported a → StatClose ε ((real a).map fun ω =>
        (tape ω,interruptedView C s least a (salt ω) (q (tape ω)))) sim) ↔
    (∃ sim : PMF (T × Nat × List Bool), ∀ a, supported a → StatClose ε ((real a).map fun ω =>
      (tape ω,compactLog prover verifier
        (connect prover verifier (compiledProver C s least a (salt ω)) (q (tape ω))).1)) sim) := by
  let ps := fun a ω => Endpoint.peers verifier_ne_prover.symm (compiledProver C s least a (salt ω)) (q (tape ω))
  exact compact_private_iff prover verifier supported real ps q tape
    (fun _ _ => rfl) (fun _ _ => Endpoint.peers_idle verifier_ne_prover.symm _ _) ε

/-- For one fixed adaptive auditor, its prior state and the exact prefix
of reply bits it received suffice. No simulation of unread suffixes,
challenge counts, or frame boundaries is needed. -/
theorem compiled_bits_private_iff (lo : 22 ≤ (shape).m) (hi : (shape).m ≤ 35)
    {Ω T : Type} (supported : Witness → Prop) (real : Witness → PMF Ω)
    (salt : Ω → List Bool) (tape : Ω → T) (q : T → Endpoint Party Bool A) (ε : ℝ≥0∞) :
    (∃ sim : PMF (T × Interruptions Party Bool A),
      ∀ a, supported a → StatClose ε ((real a).map fun ω =>
        (tape ω,interruptedView C s least a (salt ω) (q (tape ω)))) sim) ↔
    (∃ sim : PMF (T × List Bool), ∀ a, supported a → StatClose ε ((real a).map fun ω =>
      (tape ω,incoming verifier prover (q (tape ω)) (compiledProver C s least a (salt ω)))) sim) := by
  simp only [incoming,connect_swap_log verifier prover]
  rw [compiled_deliveries_private_iff C s least supported real salt tape q ε]
  constructor
  · rintro ⟨sim,close⟩
    let bits := fun z : T × Nat × List Bool => (z.1,z.2.2)
    refine ⟨sim.map bits,fun a ha => ?_⟩
    simpa only [PMF.map_comp,Function.comp_def,bits,compactLog] using (close a ha).map bits
  · rintro ⟨sim,close⟩
    let read := fun z : T × List Bool =>
      (z.1,compactLog prover verifier (replayBits shape (q z.1) z.2))
    refine ⟨sim.map read,fun a ha => ?_⟩
    simpa only [PMF.map_comp,Function.comp_def,read,replayBits_eq C s least lo hi] using
      (close a ha).map read

/-- Conditional transfer for the actual bit record, uniformly over
public inputs. The same simulator must handle every supported opening.
Charge reconstruction to its budget. -/
theorem argument_bits_simulated {Public Auditor Ω T : Type}
    (statement : Public → DecidedStatement D commit)
    (lo : ∀ x, 22 ≤ (constraints C (statement x) least).m)
    (hi : ∀ x, (constraints C (statement x) least).m ≤ 35)
    (supported : Public → Witness → Prop)
    (real : Auditor → Public → Witness → PMF Ω)
    (salt : Public → Ω → Message) (tape : Auditor → Public → Ω → T)
    (q : Auditor → Public → T → Endpoint Party Bool A)
    (efficient : (Public → PMF (T × Message)) → Prop)
    (close : PMF (T × Message) → PMF (T × Message) → Prop)
    (cost : (Public → PMF (T × Interruptions Party Bool A)) → Prop)
    (compareView : PMF (T × Interruptions Party Bool A) → PMF (T × Interruptions Party Bool A) → Prop)
    (cheap : ∀ y sim, efficient sim → cost fun x =>
      (sim x).map (replayView prover verifier (replayBits (constraints C (statement x) least)) (q y x)))
    (stable : ∀ y x p r, close p r →
      let f := replayView prover verifier (replayBits (constraints C (statement x) least)) (q y x)
      compareView (p.map f) (r.map f))
    (bits : Simulated (fun y x a => (real y x a).map fun ω =>
      let t := tape y x ω
      (t,incoming verifier prover (q y x t) (compiledProver C (statement x) least a (salt x ω)))) supported efficient close) :
    Simulated (fun y x a => (real y x a).map fun ω =>
      let t := tape y x ω
      (t,interruptedView C (statement x) least a (salt x ω) (q y x t))) supported cost compareView := by
  refine bits.execution
    (fun y x p => p.map (replayView prover verifier (replayBits (constraints C (statement x) least)) (q y x))) ?_ stable cheap
  intro y x a _
  simp only [PMF.map_comp,Function.comp_def,replayBits_view C (statement x) least (lo x) (hi x)]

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
  simp only [replyView_eq]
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
      ∃ sim : PMF (T × Interruptions Party Bool A),
        ∀ a, supported a → StatClose ε ((real a).map fun ω =>
          (tape ω, interruptedView C s least a (salt ω) (q (tape ω)))) sim) ↔
    (∀ (A : Type) (q : T → Endpoint Party Bool A),
      ∃ sim : PMF (T × List (Party × Message)), ∀ a, supported a →
        StatClose ε ((real a).map fun ω =>
          (tape ω,messageView C s least a (salt ω) (q (tape ω)))) sim) := by
  constructor
  · intro all B q
    let b := fun t => buffering C s least (q t)
    obtain ⟨sim,close⟩ := (compiled_bits_private_iff C s least lo hi supported real salt tape b ε).mp (all _ b)
    let read := fun (x : T × List Bool) =>
      (x.1,Phase.rebuild (Phase.messageAuditor (phase).turns (q x.1)) sizes x.2)
    refine ⟨sim.map read,fun a ha => ?_⟩
    have h := (close a ha).map read
    rw [PMF.map_comp] at h
    simp only [Function.comp_def,read,b,incoming,connect_swap_log verifier prover,
      buffered_view C s least lo hi] at h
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
      ∃ sim : PMF (T × Interruptions Party Bool A),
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
