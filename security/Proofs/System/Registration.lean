module

public import Definitions.System.Registration
public import Proofs.Model.Argument
public import Proofs.Core.Site

/-!
# Registration: the proofs

The run that registers first, against a registration and a program of the run at it, is the run at that
registration against that program, the registration put beside its output (`Interaction.value_registerFirst`): the
registration is the program's first message, and no coin comes before it. `RegisteredFirst` is that with the
subprotocol's guarantee at the registration, where it passes the check, and nothing accepted where it does not.

The statement's premises hold together at the example's log on site, which passes the check and which the verifier
accepts (`RegisteredFirst_honest`). Its conclusion fails where the registration is sent after a coin
(`RegisteredFirst_nontrivial`): at every registration the subprotocol that accepts where a fair coin lands on it,
and enforces the set of no circuit, enforces it with error one half, and against the prover who registers the coin
it has seen the verifier accepts on every run.
-/

@[expose] public section

namespace Verity

open scoped ENNReal

universe u v

/-- The run that registers first against `P` is the run at `P`'s registration against `P`'s program there. -/
theorem Interaction.value_registerFirst {α Θ : Type} {C : Type u} (I : Θ → Interaction.{u, v} α C)
    (P : (Interaction.registerFirst I).Program) (Ev : Θ × α → Prop) :
    Game.value Ev ((Interaction.registerFirst I).run P) =
      Game.value (fun a => Ev (P.1, a)) ((I P.1).run P.2) := by
  change Game.value Ev (((I P.1).game.map (Prod.mk P.1)).against
    (Game.Strategy.toMap (Prod.mk P.1) (I P.1).game ((I P.1).play P.2))) = _
  rw [Game.value_against, Game.prob_map, Game.Strategy.ofMap_toMap]
  exact (Game.value_against _ _ _).symm

namespace SecurityProofs

theorem RegisteredFirst : Guarantees.RegisteredFirst := by
  intro α Θ C I ok p ε henf herr P
  change Game.value _ ((Interaction.registerFirst I).run P) ≤ ε
  rw [Interaction.value_registerFirst]
  by_cases h : ok P.1
  · exact ((Game.value_mono (fun a ha => ⟨ha.1.2, ha.2⟩) _).trans (henf P.1 h P.2)).trans (herr P.1 h)
  · exact (Game.value_mono (fun a ha => h ha.1.1) _).trans ((Game.value_false _).le.trans zero_le)

open Verity.Registration.Example in
/-- **`RegisteredFirst`'s honest lemma**: its premises hold together at a registration the verifier accepts. The
registration is a log, its check the check on site, and at every log the run has no coin and the subprotocol
accepts it and enforces every circuit: it enforces its set with no error, the example's log passes the check, and
the verifier accepts the program that registers it. -/
theorem RegisteredFirst_honest :
    (∀ log : Registration, Registration.Valid digests auditor .onsite log →
        (⟨fun _ => True, fun _ => Set.univ, 0⟩ : Narrowing Unit Unit).Enforces
          (Interaction.coins Unit fun _ => ())) ∧
      (Narrowing.atRegistered (Registration.Valid digests auditor .onsite)
        (fun _ => (⟨fun _ => True, fun _ => Set.univ, 0⟩ : Narrowing Unit Unit)) 0).verdict ([onsite], ()) :=
  ⟨fun _ _ => (enforces_coins_iff _ _).2 (Verity.sound_of_imp _ fun _ _ => Set.mem_univ _), onsite_valid, trivial⟩

/-- The run in which the verifier flips a fair coin and the prover then registers a bit, having seen it. -/
def registersLate : Interaction (Bool × Bool) Unit where
  game := .coin Bool fun ω => .send Bool fun θ => .ret (θ, ω)
  Program := Unit
  play _ ω := ⟨ω, PUnit.unit⟩
  circuit _ _ := ()

/-- **`RegisteredFirst`'s nontrivial lemma**: its conclusion fails where the registration is sent after a coin. At
every bit `θ` the subprotocol that accepts where a fair coin lands on `θ`, and enforces the set of no circuit,
enforces it with error one half; and in the run where the prover registers after the coin, the subprotocols at the
registration do not enforce their set with that error. -/
theorem RegisteredFirst_nontrivial :
    (∀ θ : Bool, (⟨fun ω => ω = θ, fun _ => ∅, 2⁻¹⟩ : Narrowing Bool Unit).Enforces
        (Interaction.coins Bool fun _ => ())) ∧
      ¬ (Narrowing.atRegistered (fun _ : Bool => True)
        (fun θ => (⟨fun ω => ω = θ, fun _ => ∅, 2⁻¹⟩ : Narrowing Bool Unit)) 2⁻¹).Enforces
          registersLate := by
  refine ⟨fun θ => (enforces_coins_iff _ _).2 ?_, fun h => ?_⟩
  · rw [sound_flip_iff]
    cases θ <;> simp [Game.prCoin, Game.avg]
  · have h0 := h ()
    simp [Sound, Narrowing.atRegistered, registersLate, Interaction.run, Game.against, Game.value] at h0
    rw [ENNReal.mul_inv_cancel two_ne_zero ENNReal.ofNat_ne_top, one_mul] at h0
    exact absurd h0 (not_le_of_gt ENNReal.one_lt_two)

end SecurityProofs

end Verity
