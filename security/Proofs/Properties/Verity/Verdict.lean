module

public import Properties.Verity.Game
public import Properties.Remote
public import Proofs.System.Policy.InferenceOnly
public import Proofs.System.Run.Verdict
public import Proofs.Properties.Verity.InferenceOnly
public import Proofs.Properties.Verity.Soundness

/-!
# A composite's compiled verifier enforces its subprotocols' sets

`VerdictEnforces` at a composite's compiled verifier. The run is the causal game after the parameters, the
committed files and the commitment (`Vocab.game`), the verdict is the compiled verifier's acceptance of files that
passed the commit phase's check, the claims are the composite's subprotocols' (`Vocab.Holds`) and the errors theirs
at a strategy (`Vocab.error`), so its hypothesis on the game is `Vocab.SoundnessAt`.

With the argument that acceptance excludes the prohibited computations (`Vocab.secure`): where no feasible
computation in every subprotocol's set is prohibited, the compiled verifier accepts while the strategy's computation
is feasible and prohibited with probability at most `δ`. `Vocab.remote_secure` and `Vocab.onsite_secure` are it at
the two lists `run` accepts, the verifier's soundness from its subprotocols' targets.

The policy's compiled check reaches the argument's (`compliesNested_of_policyHeld`): what remote's acceptance
establishes of the policy's case (`Properties.Remote.PolicyHeld`) gives, at every circuit the registered program
lays out, the policy's verdict at blocks the proof blocks lie inside: of the circuit itself where it is Boolean,
and of the circuit at the bit level (`RegisteredCircuit.bits`) at any width.
-/

@[expose] public section

namespace Verity

open scoped ENNReal

universe u

variable {ι α : Type} [Fintype α] {d : ResourceAccounting.Device ι}

/-- **A composite's compiled verifier enforces its subprotocols' sets**: where composite `k`'s compiled verifier is
sound for its subprotocols' claims (`Vocab.SoundnessAt`) and those claims are about what the machines computed
(`Guarantees.ClaimsComputed`, each subprotocol `a` at its set `D a`), its acceptance of files that passed the commit
phase's check enforces the circuits in every `D a`, with error `δ`, in the run of the strategies whose errors add to
at most `δ`. -/
theorem Vocab.enforces (V : Vocab d α) (k : Verity.Registration.Composite) (θ : ByteArray) (F : Array ByteArray)
    (c : ByteArray) (δ : ℝ≥0∞) {C : Type u} (circuit : Game.Strategy (V.game θ F c) → Exchange → C)
    (D : Subprotocol → Exchange → Set C) (hS : V.SoundnessAt k)
    (hC : Guarantees.ClaimsComputed (V.game θ F c) (subprotocols k) (V.Holds k θ F c) circuit D) :
    (Layer.ofClaims (fun o => Accepts k o.sent ∧ V.Registered o.params o.files) (subprotocols k) D δ).Enforces
      (Interaction.atGame (V.game θ F c) (subprotocols k) (fun a σ => V.error a θ F c σ) δ circuit) :=
  SecurityProofs.VerdictEnforces _ _ _ _ _ δ circuit D
    (fun σ => (Game.prob_mono (fun _ ho => ⟨ho.1.1, ho.1.2, ho.2⟩) _ _).trans (hS θ F c σ)) hC

/-- **An accepted run of a composite's compiled verifier is not prohibited.** With `Vocab.enforces`'s premises,
and where at every exchange no computation of `H` that is in every subprotocol's set is in `B`: for every strategy
whose errors add to at most `δ`, composite `k`'s compiled verifier accepts files that passed the commit phase's
check while the strategy's computation is in `H` and in `B` with probability at most `δ`. -/
theorem Vocab.secure (V : Vocab d α) (k : Verity.Registration.Composite) (θ : ByteArray) (F : Array ByteArray)
    (c : ByteArray) (δ : ℝ≥0∞) {C : Type u} (circuit : Game.Strategy (V.game θ F c) → Exchange → C)
    (D : Subprotocol → Exchange → Set C) (H : Set C) (B : Exchange → Set C) (hS : V.SoundnessAt k)
    (hC : Guarantees.ClaimsComputed (V.game θ F c) (subprotocols k) (V.Holds k θ F c) circuit D)
    (hex : ∀ o M, (∀ a ∈ subprotocols k, M ∈ D a o) → M ∈ H → M ∉ B o)
    (P : (Interaction.atGame (V.game θ F c) (subprotocols k) (fun a σ => V.error a θ F c σ) δ circuit).Program) :
    Sound ((Interaction.atGame (V.game θ F c) (subprotocols k) (fun a σ => V.error a θ F c σ) δ circuit).run P)
      (fun o => Accepts k o.sent ∧ V.Registered o.params o.files)
      (fun o => circuit P.1 o ∈ H → circuit P.1 o ∉ B o) δ :=
  SecurityProofs.Argument _ _ H B (V.enforces k θ F c δ circuit D hS hC) (fun o _ => hex o) P

/-- **`Vocab.secure` at remote's list**, its compiled verifier's soundness from SPOT's and PoUW's targets
(`remote_soundness_of_subprotocols`). -/
theorem Vocab.remote_secure (V : Vocab d α) (θ : ByteArray) (F : Array ByteArray) (c : ByteArray) (δ : ℝ≥0∞)
    {C : Type u} (circuit : Game.Strategy (V.game θ F c) → Exchange → C) (D : Subprotocol → Exchange → Set C)
    (H : Set C) (B : Exchange → Set C) (hspot : V.SpotSound .remote) (hpouw : V.PouwSound .remote)
    (hC : Guarantees.ClaimsComputed (V.game θ F c) (subprotocols .remote) (V.Holds .remote θ F c) circuit D)
    (hex : ∀ o M, (∀ a ∈ subprotocols .remote, M ∈ D a o) → M ∈ H → M ∉ B o)
    (P : (Interaction.atGame (V.game θ F c) (subprotocols .remote) (fun a σ => V.error a θ F c σ) δ
      circuit).Program) :
    Sound ((Interaction.atGame (V.game θ F c) (subprotocols .remote) (fun a σ => V.error a θ F c σ) δ
        circuit).run P)
      (fun o => Accepts .remote o.sent ∧ V.Registered o.params o.files)
      (fun o => circuit P.1 o ∈ H → circuit P.1 o ∉ B o) δ :=
  V.secure .remote θ F c δ circuit D H B (remote_soundness_of_subprotocols ι α d V hspot hpouw) hC hex P

/-- **`Vocab.secure` at onsite's list**, its compiled verifier's soundness from its seven subprotocols' targets
(`soundness_of_subprotocols`). -/
theorem Vocab.onsite_secure (V : Vocab d α) (θ : ByteArray) (F : Array ByteArray) (c : ByteArray) (δ : ℝ≥0∞)
    {C : Type u} (circuit : Game.Strategy (V.game θ F c) → Exchange → C) (D : Subprotocol → Exchange → Set C)
    (H : Set C) (B : Exchange → Set C) (hspot : V.SpotSound .onsite) (hpouw : V.PouwSound .onsite)
    (hpolicy : V.InferenceOnlySound .onsite) (hpous : V.PousSound .onsite)
    (hpoub : V.BandwidthAuditSound .onsite) (hnet : V.NetworkAttesterSound .onsite) (hwipe : V.WipeSound .onsite)
    (hC : Guarantees.ClaimsComputed (V.game θ F c) (subprotocols .onsite) (V.Holds .onsite θ F c) circuit D)
    (hex : ∀ o M, (∀ a ∈ subprotocols .onsite, M ∈ D a o) → M ∈ H → M ∉ B o)
    (P : (Interaction.atGame (V.game θ F c) (subprotocols .onsite) (fun a σ => V.error a θ F c σ) δ
      circuit).Program) :
    Sound ((Interaction.atGame (V.game θ F c) (subprotocols .onsite) (fun a σ => V.error a θ F c σ) δ
        circuit).run P)
      (fun o => Accepts .onsite o.sent ∧ V.Registered o.params o.files)
      (fun o => circuit P.1 o ∈ H → circuit P.1 o ∉ B o) δ :=
  V.secure .onsite θ F c δ circuit D H B
    (soundness_of_subprotocols ι α d V hspot hpouw hpolicy hpous hpoub hnet hwipe) hC hex P

section Policy

open Lean (Json)
open Flock.Program (Prog)
open InferenceOnlyVerifier.Properties (Parses Expands LaysOut Names Divides)
open InferenceOnlyVerifier.Protocol (instanceOf)

/-- **What remote's acceptance establishes of the policy's case gives the argument's check.** Where the policy's
case is `Properties.Remote.PolicyHeld`, as it is on every input remote's check accepts
(`Properties.Remote.AcceptInferenceOnly`), every declared circuit `d` the registered program lays out, with the θ
the checked instance names and its owners as inference blocks, passes the argument's check at its own number of
inference blocks: `d` itself at the instance's `(Γ, ⌊αΓ⌋)` where it is Boolean, and `d` at the bit level at
`(ΓW, ⌊αΓW⌋)` where its gates are at most `W` bits wide. -/
theorem compliesNested_of_policyHeld {p : InferenceOnlyVerifier.Protocol.Params}
    {c : InferenceOnlyVerifier.Protocol.Commitment} {e : InferenceOnlyVerifier.Protocol.Evidence}
    (h : Properties.Remote.PolicyHeld p c e) :
    ∃ P : Prog, Flock.Program.decode p.program.toUTF8 = .ok P ∧
      ∀ (j' : Json) (i : InferenceOnlyVerifier.Instance) (d : RegisteredCircuit),
        Expands (instanceOf p e) j' → Parses j' i → LaysOut P d.D → Names i.theta d.θ → Divides i.owner d.𝓘 →
          (d.D.Boolean →
            Verity.Security.CompliesNested i.gamma ⌊(i.num : ℝ) / i.den * i.gamma⌋₊ d.n d) ∧
          ∀ W : ℕ, (∀ g, d.D.w g ≤ W) →
            Verity.Security.CompliesNested (i.gamma * W) ⌊(i.num : ℝ) / i.den * (i.gamma * W : ℕ)⌋₊ d.n d.bits := by
  obtain ⟨P, hP, -, -, -, hall⟩ := h
  refine ⟨P, hP, fun j' i d h1 h2 h3 h4 h5 => ?_⟩
  have hm := (hall j' i d h1 h2 h3 h4 h5).2.1
  exact ⟨fun hB => Verity.SecurityProofs.compliesNested_of_rate hB hm,
    fun W hW => Verity.SecurityProofs.compliesNested_bits hm hW⟩

end Policy

end Verity
