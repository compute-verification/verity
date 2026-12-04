module

public import Definitions.System.Policy
public import Definitions.Spot.Sampling.Layer

/-!
# The proof layer: the declared circuit is computed but for `B` proof blocks (trusted)

The proof layer is the sampled audit of the proof blocks of the circuit `d` the developer declares
(`Spot.Sampling.audit`): the developer registers, which commits a transcript of `d`'s values; the verifier samples
proof blocks by its design; and a session of the argument system proves the sampled ones. The audit's analysis
(`Spot.Sampling.ExtractionAnalysis`) names the proof blocks incorrect in the committed transcript and the argument
system's two errors at a sampled one, knowledge and binding. The sampling layer's theorem (`Spot.Sampling.Sound`)
bounds an accepted run with `B + 1` incorrect proof blocks or more.

What that says of the machines is a premise, `CommittedComputed`: the run against each program is the other parts'
coins and then that audit against a strategy, and the program's computation computes, as `d` has them, the proof
blocks correct in the strategy's committed transcript (`DeclaredOutside`). No statement derives it: a proof is about
committed values, and nothing in it says which gates produced them.

`ProofsDeclared`: with the premise, the audit enforces `DeclaredBut F d B`, with error the design's chance of
missing `B + 1` proof blocks and the argument system's two errors. The argument system is any whose analysis has the
two errors; Flock's deployed guarantees are the sampling layer's theorem at Flock's sessions.

`ReleaseDeclared`: a verdict that stands for the audit's, an outer proof of its verifier or a release by the ZK
server, enforces the same set, with the error it is sound for the audit's verdict with added
(`Verity.Guarantees.Stands`). That the recursion layer's verdict or the ZK server's release is sound for the audit's
is the premise.
-/

@[expose] public section

namespace Slowdown.Security

open Verity Verity.Game ResourceAccounting Spot.Sampling

universe v

/-- **What the audit commits is what the machines computed** (premise). The run against each program is coins `Ξ`
of the other parts and then the sampled audit of `d`'s proof blocks against a strategy `σ ξ`, the verifier's output
`out ξ o` at the audit's outcome `o`, which `view` reads back; and the program's computation is in `DeclaredOutside`
at the proof blocks incorrect in that strategy's committed transcript. -/
def CommittedComputed {L E : Type*} [DecidableEq L] {α : Type} (I : Interaction.{_, v} α (Computation L E))
    (F : Frame L) (d : RegisteredCircuit) {D : SamplingDesign (Fin d.m)} {Reg : Type}
    {session : Finset (Fin d.m) → Reg → Game Bool} (A : ExtractionAnalysis D Reg session)
    (view : α → Bool × Finset (Fin d.m)) : Prop :=
  ∀ P, ∃ (Ξ : Type) (_ : Fintype Ξ) (_ : Nonempty Ξ) (σ : Ξ → Strategy (audit D Reg session))
      (out : Ξ → Bool × Finset (Fin d.m) → α),
    (∀ Ev, Game.value Ev (I.run P) = avg fun ξ => prob (fun o => Ev (out ξ o)) (audit D Reg session) (σ ξ)) ∧
      ∀ ξ o, view (out ξ o) = o ∧
        I.circuit P (out ξ o) ∈ DeclaredOutside F d (A.incorrect (A.committedOf (σ ξ)))

/-- **The sampled audit as a subprotocol**: it accepts where the audit does, and enforces that the declared gates
are `d`, computed as `d` has them but for `B` proof blocks, with error the design's chance of missing `B + 1` proof
blocks and the argument system's knowledge and binding errors. -/
noncomputable def proofs {L E : Type*} [DecidableEq L] {α : Type} (F : Frame L) (d : RegisteredCircuit)
    (D : SamplingDesign (Fin d.m)) (view : α → Bool × Finset (Fin d.m)) (B : ℕ) (εks εbind : ENNReal) :
    Narrowing α (Computation L E) :=
  ⟨fun a => (view a).1 = true, fun _ => DeclaredBut F d B, D.miss (B + 1) + εks + εbind⟩

end Slowdown.Security

namespace Slowdown.Guarantees

open Verity Verity.Game ResourceAccounting Slowdown.Security Spot.Sampling

universe v

/-- **The proof layer enforces the declared circuit but for `B` proof blocks.** The audit samples `d`'s proof blocks
by the design `D` and runs the argument system's `session` on the sample, with the analysis `A`. Where the argument
system's knowledge error is at most `εks` and its binding error at most `εbind` at a sampled proof block, from every
state of the developer, and what the audit commits is what the machines computed (`CommittedComputed`), the audit
enforces `DeclaredBut F d B` with error `D.miss (B + 1) + εks + εbind`. -/
def ProofsDeclared : Prop :=
  ∀ {L E : Type*} [DecidableEq L] {α : Type} (I : Interaction.{_, v} α (Computation L E)) (F : Frame L)
    (d : RegisteredCircuit) (D : SamplingDesign (Fin d.m)) (Reg : Type)
    (session : Finset (Fin d.m) → Reg → Game Bool) (A : ExtractionAnalysis D Reg session)
    (view : α → Bool × Finset (Fin d.m)) (B : ℕ) (εks εbind : ENNReal),
    A.KnowledgeSound (fun _ _ => εks) → A.BindSound (fun _ _ => εbind) → CommittedComputed I F d A view →
    (proofs F d D view B εks εbind).Enforces I

/-- **The proof layer behind a verdict enforces the same set.** `release` is the verdict the auditor reads in place
of the audit's: an outer proof's, of the audit's verifier, or the ZK server's release. Where against every program
it is sound for the audit's verdict with error `κ`, and the audit enforces `DeclaredBut F d B`, the audit behind
`release` enforces it with `κ` added to its error. -/
def ReleaseDeclared : Prop :=
  ∀ {L E : Type*} [DecidableEq L] {α : Type} (I : Interaction.{_, v} α (Computation L E)) (F : Frame L)
    (d : RegisteredCircuit) (D : SamplingDesign (Fin d.m)) (view : α → Bool × Finset (Fin d.m)) (B : ℕ)
    (εks εbind κ : ENNReal) (release : α → Prop),
    (∀ P, Sound (I.run P) release (fun a => (view a).1 = true) κ) → (proofs F d D view B εks εbind).Enforces I →
    ((proofs F d D view B εks εbind).behind release κ).Enforces I

end Slowdown.Guarantees
