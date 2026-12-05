module

public import Proofs.System.Proof.Spot
public import Proofs.Flock.SpotFlock.Sampling.FlockBatched

/-!
# Flock: the proof layer at Flock's session

`FlockDeclared` is `ProofsDeclared` at Flock: the session of several tables
(`Spot.Sampling.Partition.batchedSession`) with its analysis (`analysisB`), whose knowledge error Flock's own
theorem gives (`flock_batched_knowledgeSound`).
-/

@[expose] public section

namespace Verity.SecurityProofs

open Verity Verity.Game ResourceAccounting Verity.Security Spot.Sampling

universe v

open Spot.Sampling.Partition FlockSoundness in
/-- **Flock's audit enforces the declared circuit but for `B` proof blocks.** The audit samples the proof blocks of
the partition `P` of `d`'s Boolean circuit `C` and proves the sample in one Flock session of the tables `plan`
gives, each sampled proof block read from its table by `decode`, which the lowering holds to the block
(`LoweringSoundB`). Where Flock's knowledge term over `Kr` reruns is at most `εks` and the binding error at most
`εbind`, from every state of the developer, and what the audit commits is what the machines computed
(`CommittedComputed`), the audit enforces `DeclaredBut F d B` with error `D.miss (B + 1) + εks + εbind`. -/
theorem FlockDeclared {L E : Type*} [DecidableEq L] {α : Type} (I : Interaction.{_, v} α (Computation L E))
    (F : Frame L) (d : RegisteredCircuit) {C : Verity.Boolean.Circuit} (P : Spot.Sampling.Partition C d.m)
    {Reg Dg : Type} [Inhabited Dg] (H : List UInt8 → Dg) (enc : Merkle.Enc (List FlockLevel3.GF128) Dg) {mPts : ℕ}
    (plan : Finset (Fin d.m) → Reg → List (TabSpec mPts))
    (tab : (S : Finset (Fin d.m)) → (R : Reg) → Fin d.m → Fin (plan S R).length) (D : Spot.Sampling.SamplingDesign d.m)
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

end Verity.SecurityProofs
