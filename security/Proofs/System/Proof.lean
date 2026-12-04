module

public import Definitions.System.Proof
public import Proofs.Model.Argument
public import Proofs.Spot.Sampling.Extraction
public import Proofs.Flock.SpotFlock.Sampling.FlockBatched

/-!
# The proof layer: the proof

`ProofsDeclared` is the sampling layer's count curve (`Spot.Sampling.extraction_audit_count`) at `B + 1`, at each
value of the other parts' coins: a computation outside `DeclaredBut F d B` that computes the proof blocks correct in
the committed transcript has more than `B` incorrect ones.

`ReleaseDeclared` is `Stands` at the audit. `FlockDeclared` is `ProofsDeclared` at Flock: the session of several
tables (`Spot.Sampling.Partition.batchedSession`) with its analysis (`analysisB`), whose knowledge error Flock's own
theorem gives (`flock_batched_knowledgeSound`).
-/

@[expose] public section

namespace Slowdown.SecurityProofs

open Verity Verity.Game ResourceAccounting Slowdown.Security Spot.Sampling

universe v

theorem ProofsDeclared : Guarantees.ProofsDeclared := by
  intro L E _ α I F d D Reg session A view B εks εbind hks hbind htie P
  obtain ⟨Ξ, _, _, σ, out, hrun, hc⟩ := htie P
  change Game.value (fun a => (view a).1 = true ∧ ¬ I.circuit P a ∈ DeclaredBut F d B) (I.run P) ≤ _
  rw [hrun]
  refine (avg_mono fun ξ => ?_).trans (avg_const _).le
  refine (prob_mono (fun o ho => ?_) _ _).trans (extraction_audit_count A hks hbind (B + 1) (σ ξ))
  rw [(hc ξ o).1] at ho
  exact ⟨ho.1, Nat.lt_of_not_le fun hle => ho.2 ⟨_, hle, (hc ξ o).2⟩⟩

theorem ReleaseDeclared : Guarantees.ReleaseDeclared := by
  intro L E _ α I F d D view B εks εbind κ release hrel henf
  exact Verity.SecurityProofs.Stands I _ release κ hrel henf

open Spot.Sampling.Partition FlockSoundness in
/-- **Flock's audit enforces the declared circuit but for `B` proof blocks.** The audit samples the proof blocks of
the partition `P` of `d`'s Boolean circuit `C` and proves the sample in one Flock session of the tables `plan`
gives, each sampled proof block read from its table by `decode`, which the lowering holds to the block
(`LoweringSoundB`). Where Flock's knowledge term over `Kr` reruns is at most `εks` and the binding error at most
`εbind`, from every state of the developer, and what the audit commits is what the machines computed
(`CommittedComputed`), the audit enforces `DeclaredBut F d B` with error `D.miss (B + 1) + εks + εbind`. -/
theorem FlockDeclared {L E : Type*} [DecidableEq L] {α : Type} (I : Interaction.{_, v} α (Computation L E))
    (F : Frame L) (d : RegisteredCircuit) {C : Verity.Boolean.Circuit} (P : Partition C d.m)
    {Reg Dg : Type} [Inhabited Dg] (H : List UInt8 → Dg) (enc : Merkle.Enc (List FlockLevel3.GF128) Dg) {mPts : ℕ}
    (plan : Finset (Fin d.m) → Reg → List (TabSpec mPts))
    (tab : (S : Finset (Fin d.m)) → (R : Reg) → Fin d.m → Fin (plan S R).length) (D : SamplingDesign d.m)
    (decode : DecoderB (C := C) (Reg := Reg) plan tab)
    (Xc : (R : Reg) → Cont D Reg (batchedSession H enc plan) R → (Fin C.N → Bool)) {Kr : ℕ} (hK : 1 ≤ Kr)
    (hlow : P.LoweringSoundB plan tab decode) (view : α → Bool × Finset (Fin d.m)) (B : ℕ) (εks εbind : ENNReal)
    (hks : ∀ R τ, ksAvgB (L := D) H enc plan Kr R τ ≤ εks)
    (hbind : (P.analysisB H enc plan tab decode Xc Kr hlow).BindSound fun _ _ => εbind)
    (htie : CommittedComputed I F d (P.analysisB H enc plan tab decode Xc Kr hlow) view) :
    (proofs F d D view B εks εbind).Enforces I :=
  ProofsDeclared I F d D Reg _ _ view B εks εbind
    (fun R τ tgt => (P.flock_batched_knowledgeSound H enc plan tab decode Xc hK hlow R τ tgt).trans (hks R τ))
    hbind htie

end Slowdown.SecurityProofs
