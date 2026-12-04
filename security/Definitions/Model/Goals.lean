module

public import Definitions.Model.Argument

/-!
# The goals beside soundness (trusted)

Soundness is `Verity.Guarantees.Argument`, over the run of an arbitrary program of the developer against the
attester and the verifier (`Verity.Interaction`). The other four goals are about the prover of a good workload.

* Completeness: against the attester and the verifier, the prover's circuit is feasible (`Interaction.Feasible`)
  and the verifier rejects with probability at most `η` (`Narrowing.Accepts`). It is built as soundness is
  (`Guarantees.Passes`): a program each subprotocol of a list accepts, the list accepts, with the `η`s added.
* The other three are over the prover against arbitrary programs of the auditor (`Honest`): the auditor's programs
  send the messages, and the coins are the prover's. `Honest.NonInterfering`: the developer's output is the
  workload's. `Honest.Efficient`: the developer's circuit costs at most `(1 + γ)` times the workload's and `κ`.
  `Honest.Private`, over the provers of a family of workloads and inputs: one simulator, given one bit computed
  from the attester's view, produces the verifier's view of every one of them, to within `ε` on every event. It is
  statistical, and it reads no bound on the simulator's work.

No statement here says a protocol has them.
-/

@[expose] public section

namespace Verity

open scoped ENNReal

universe u v w

/-- **The program's circuit is feasible**: in `H` at every output. -/
def Interaction.Feasible {α : Type} {C : Type u} (I : Interaction.{u, v} α C) (P : I.Program) (H : Set C) : Prop :=
  ∀ a, I.circuit P a ∈ H

/-- **The verifier accepts the program outside `η`**: it rejects with probability at most `η`. -/
def Narrowing.Accepts {α : Type} {C : Type u} (p : Narrowing α C) (I : Interaction.{u, v} α C) (P : I.Program)
    (η : ℝ≥0∞) : Prop :=
  Game.value (fun a => ¬ p.verdict a) (I.run P) ≤ η

/-- **A program each subprotocol accepts, the list accepts**: a program `P` that each subprotocol `p` of `ps`
accepts outside `η p`, the list accepts outside their sum. -/
def Guarantees.Passes : Prop :=
  ∀ {α : Type} {C : Type u} (I : Interaction.{u, v} α C) (P : I.Program) (ps : List (Narrowing α C))
    (η : Narrowing α C → ℝ≥0∞), (∀ p ∈ ps, p.Accepts I P (η p)) → (Narrowing.all ps).Accepts I P (ps.map η).sum

/-- **The prover of a workload on an input against the auditor's programs** `Aud`, each an attester and a verifier:
the game's messages are theirs and its coins the prover's, and its output is the verifier's view. -/
structure Honest (Aud : Type v) (ν : Type) (C : Type u) (Y : Type w) where
  game : Game ν
  /-- the messages the auditor's programs send -/
  play : Aud → game.Strategy
  /-- the developer's output: what it delivers, other than its messages to the attester and the verifier -/
  output : Aud → ν → Y
  /-- the developer's circuit -/
  circuit : Aud → ν → C
  /-- the one bit computed from the attester's view -/
  bit : Aud → ν → Bool

namespace Honest

variable {Aud : Type v} {ν : Type} {C : Type u} {Y : Type w}

/-- The run against the auditor's programs `Q`. -/
def run (h : Honest Aud ν C Y) (Q : Aud) : Game ν := h.game.against (h.play Q)

/-- **Non-interference**: whatever the auditor's programs do, the developer's output is `y`, the workload's. -/
def NonInterfering (h : Honest Aud ν C Y) (y : Y) : Prop :=
  ∀ Q, Game.value (fun v => h.output Q v ≠ y) (h.run Q) = 0

/-- **Efficiency**: whatever the auditor's programs do, the developer's circuit costs at most `(1 + γ) base + κ`,
`base` the cost of the workload's circuit. -/
def Efficient (h : Honest Aud ν C Y) (cost : C → ℝ) (base γ κ : ℝ) : Prop :=
  ∀ Q, Game.value (fun v => (1 + γ) * base + κ < cost (h.circuit Q v)) (h.run Q) = 0

/-- **Privacy** of the provers `h i`, one for each workload and input `i`: for all programs `Q` of the auditor
there is a simulator, with coins `Ω`, that is given only the one bit and whose output is as likely in every event
`Ev` as the verifier's view of every `h i`, to within `ε`. The simulator is not given `i`. -/
def Private {ι : Type*} (h : ι → Honest Aud ν C Y) (ε : ℝ≥0∞) : Prop :=
  ∀ Q, ∃ (Ω : Type) (_ : Fintype Ω) (_ : Nonempty Ω) (sim : Bool → Ω → ν), ∀ i (Ev : ν → Prop),
    Game.value Ev ((h i).run Q) ≤
      ∑ a : Bool, Game.value (fun v => (h i).bit Q v = a) ((h i).run Q) *
        Game.value (fun c => Ev (sim a c)) (Game.draw Ω) + ε

end Honest

end Verity
