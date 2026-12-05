module

public import Definitions.Model.Argument

/-!
# Registration: θ is fixed before the run (trusted)

Registration is no layer: it has no set and no error. Every layer is stated at its public parameters, and the
prover chooses some of them: the registered information θ, the first part of the declared circuit, with the circuit
it declares. Registration is what makes those parameters. The prover sends them before the verifier flips a coin,
and the verifier checks what was sent.

`Interaction.registerFirst` is that run: the prover sends a registration `θ`, and then the run at `θ` is played
(`I θ`), the verifier's output the registration with that run's. A program of it is a registration with a program
of the run at it, so the prover chooses the run it plays, and no coin is flipped before it does.
`Layer.atRegistered` is a family of subprotocols, one at each registration, as one subprotocol of that run: it
accepts where the check `ok` of the registration passes and the subprotocol at the registration accepts, and it
enforces that subprotocol's set.

`RegisteredFirst` is registration's statement: where at every registration that passes the check the subprotocol
there enforces its set with error at most `ε`, the family enforces its sets in the run that registers first, with
error `ε`. So a statement at a public registration is one about the prover who picks it. In the tree a registration
is the log (`Verity.Registration`), which holds θ (`Registration.theta`) and each day's declared circuit
(`Registration.declared`), and `ok` is the verifier's check of it (`Registration.Valid`).

The statement rests on the order: a registration sent after a coin is a message, which may depend on the coin. The
circuits are of one type at every registration, so the hardware a statement is at is a public parameter and no part
of what the prover registers.
-/

@[expose] public section

namespace Verity

open scoped ENNReal

universe u v

variable {α Θ : Type} {C : Type u}

/-- **The run that registers first**: the prover sends a registration `θ` before any coin, and then the run at `θ`
is played, the verifier's output the registration with that run's. -/
def Interaction.registerFirst (I : Θ → Interaction.{u, v} α C) : Interaction.{u, v} (Θ × α) C where
  game := .send Θ fun θ => (I θ).game.map (Prod.mk θ)
  Program := (θ : Θ) × (I θ).Program
  play P := ⟨P.1, Game.Strategy.toMap (Prod.mk P.1) (I P.1).game ((I P.1).play P.2)⟩
  circuit P x := (I P.1).circuit P.2 x.2

/-- **The subprotocols at the registration**: `p θ` is the subprotocol at the registration `θ`. At the output of the
run that registers first it accepts where the check `ok` of the registration passes and the subprotocol at it
accepts, and it enforces that subprotocol's set, with the error `ε`. -/
def Layer.atRegistered (ok : Θ → Prop) (p : Θ → Layer α C) (ε : ℝ≥0∞) : Layer (Θ × α) C :=
  ⟨fun x => ok x.1 ∧ (p x.1).verdict x.2, fun x => (p x.1).enforced x.2, ε⟩

/-- **What a subprotocol enforces at every registration, it enforces of the prover who registers first.** `I θ` is
the run at the registration `θ` and `p θ` the subprotocol there. Where at every registration that passes the check
`ok` the subprotocol enforces its set in the run, with error at most `ε`, the subprotocols at the registration
enforce their set in the run that registers first: for every registration and every program, the verifier accepts,
the registration passing the check, while the program's circuit is outside the set at that registration with
probability at most `ε`. -/
def Guarantees.RegisteredFirst : Prop :=
  ∀ {α Θ : Type} {C : Type u} (I : Θ → Interaction.{u, v} α C) (ok : Θ → Prop) (p : Θ → Layer α C)
    (ε : ℝ≥0∞), (∀ θ, ok θ → (p θ).Enforces (I θ)) → (∀ θ, ok θ → (p θ).error ≤ ε) →
    (Layer.atRegistered ok p ε).Enforces (Interaction.registerFirst I)

end Verity
