module

public import Definitions.Model.Argument

/-!
# The verifier's verdict (trusted)

A deployment's verifier is one compiled check of everything the developer sent. Its soundness is stated in its own
game, over the developer's strategies: it accepts while the claim of one of its subprotocols fails with probability
at most their errors added, each error a function of the strategy.

To the argument that verifier is one layer of the one run. The run is the verifier's game, a program a strategy
whose errors add to at most `δ`, and its circuit what the strategy computes (`Interaction.atGame`). The verdict is
the verifier's, and the set is the circuits in every subprotocol's set (`Layer.ofClaims`). `ClaimsComputed` is
the premise that ties it to the machines: where a subprotocol's claim holds of a play, the circuit the strategy
computes is in that subprotocol's set. With it, the verifier's soundness in its game is that the layer is
enforced (`VerdictEnforces`). The verifier alone is a configuration (`Parameters.ofClaims`), the public parameters
that enable that one layer, and its statement is the one statement (`Guarantees.Secure`) at it.
-/

@[expose] public section

namespace Verity

open scoped ENNReal

universe u

variable {β A : Type} {C : Type u}

/-- **The run at a verifier's game** `g`, whose subprotocols `S` each have an error at a strategy: a program is a
strategy whose errors add to at most `δ`, and its circuit is `circuit` at the strategy and the output. -/
def Interaction.atGame (g : Game β) (S : Finset A) (error : A → g.Strategy → ℝ≥0∞) (δ : ℝ≥0∞)
    (circuit : g.Strategy → β → C) : Interaction.{u, 0} β C :=
  ⟨g, {σ : g.Strategy // ∑ a ∈ S, error a σ ≤ δ}, Subtype.val, fun σ => circuit σ.1⟩

/-- **A verifier of subprotocols `S`, to the argument**: its verdict is `accept`, it enforces the circuits in the
set `D a` of each of its subprotocols `a`, and its error is `δ`. -/
def Layer.ofClaims (accept : β → Prop) (S : Finset A) (D : A → β → Set C) (δ : ℝ≥0∞) : Layer β C :=
  ⟨accept, fun o => {M | ∀ a ∈ S, M ∈ D a o}, δ⟩

/-- **A compiled verifier's configuration**: the public parameters that enable one subprotocol, the verifier of
subprotocols `S` (`Layer.ofClaims`), with the feasible computations `H` and the prohibited ones `B`. -/
def Parameters.ofClaims (accept : β → Prop) (S : Finset A) (D : A → β → Set C) (δ : ℝ≥0∞) (H : Set C)
    (B : β → Set C) : Parameters β C :=
  ⟨[Layer.ofClaims accept S D δ], H, B⟩

namespace Guarantees

/-- **The claims are about what the machines computed**: for every strategy and output, where the claim of a
subprotocol `a` of `S` holds of the play (`holds`), the circuit the strategy computes is in `a`'s set `D a`. -/
def ClaimsComputed (g : Game β) (S : Finset A) (holds : g.Strategy → A → β → Prop) (circuit : g.Strategy → β → C)
    (D : A → β → Set C) : Prop :=
  ∀ σ o, ∀ a ∈ S, holds σ a o → circuit σ o ∈ D a o

/-- **A verifier that is sound for its subprotocols' claims enforces their sets.** In a game `g`, where for every
strategy the verifier accepts while the claim of one of its subprotocols `S` fails with probability at most their
errors at the strategy added, and the claims are about what the machines computed (`ClaimsComputed`): the verifier
enforces the circuits in every subprotocol's set, with error `δ`, in the run of the strategies whose errors add to
at most `δ`. -/
def VerdictEnforces : Prop :=
  ∀ {β A : Type} {C : Type u} (g : Game β) (S : Finset A) (accept : β → Prop)
    (holds : g.Strategy → A → β → Prop) (error : A → g.Strategy → ℝ≥0∞) (δ : ℝ≥0∞)
    (circuit : g.Strategy → β → C) (D : A → β → Set C),
    (∀ σ, Game.prob (fun o => accept o ∧ ∃ a ∈ S, ¬ holds σ a o) g σ ≤ ∑ a ∈ S, error a σ) →
    ClaimsComputed g S holds circuit D →
    (Layer.ofClaims accept S D δ).Enforces (Interaction.atGame g S error δ circuit)

end Guarantees

end Verity
