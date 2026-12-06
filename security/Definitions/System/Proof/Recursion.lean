module

public import Definitions.System.Proof.Spot

/-!
# Recursion and the outer prover: the proof layer behind the verdict the auditor reads (trusted)

`ReleaseDeclared`: a verdict that stands for the sampled audit's, an outer proof of its verifier or a release by the
outer prover, enforces the same set, with the error it is sound for the audit's verdict with added
(`Verity.Guarantees.Stands`).

That the recursion layer's verdict or the outer prover's release is sound for the audit's is a premise,
`ReleaseStands`. It is about two verdicts of one run and names no set of computations: this layer narrows nothing
of its own, and carries the audit's set to the verdict the auditor reads. No statement derives it. The verifier
refuses the recursive form by name (`Flock.RecSetup.RECURSION_REFUSED`), and the recursion's knowledge soundness is
stated (`Flock.Guarantees.RecursiveKS`) and not proved.
-/

@[expose] public section

namespace Verity.Security

open Verity

universe u v

/-- **The release stands for the audit's verdict** (premise). Against every program, the run is accepted at
`release`, the verdict the auditor reads, while the audit's own verdict, which `view` reads, rejects, with
probability at most `κ`. -/
def ReleaseStands {C : Type u} {α U : Type} (I : Interaction.{u, v} α C) (release : α → Prop)
    (view : α → Bool × Finset U) (κ : ENNReal) : Prop :=
  ∀ P, Sound (I.run P) release (fun a => (view a).1 = true) κ

end Verity.Security

namespace Verity.Guarantees

open Verity ResourceAccounting Verity.Security Spot.Sampling

universe v

/-- **The proof layer behind a verdict enforces the same set.** `release` is the verdict the auditor reads in place
of the audit's: an outer proof's, of the audit's verifier, or the outer prover's release. Where it stands for the
audit's verdict with error `κ` (`ReleaseStands`), and the audit enforces `DeclaredBut F d B`, the audit behind
`release` enforces it with `κ` added to its error. -/
def ReleaseDeclared : Prop :=
  ∀ {L E : Type*} [DecidableEq L] {α : Type} (I : Interaction.{_, v} α (Computation L E)) (F : Frame L)
    (d : RegisteredCircuit) (D : SamplingDesign (Fin d.m)) (view : α → Bool × Finset (Fin d.m)) (B : ℕ)
    (εks εbind κ : ENNReal) (release : α → Prop),
    ReleaseStands I release view κ → (proofs F d D view B εks εbind).Enforces I →
    ((proofs F d D view B εks εbind).behind release κ).Enforces I

end Verity.Guarantees
