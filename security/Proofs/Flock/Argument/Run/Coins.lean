import Proofs.Core.Game.Tapes
import Definitions.Core.Uniform

/-!
# A uniform experiment as the coins of one play

`Draws g s Ω` reads the uniform coins `Ω` of a run as the coins the strategy `s` meets in the game `g`; `Ω` may hold
more than the play reads. `Draws.pr_out`: a uniform point of `Ω` gives the play's distribution.
-/

namespace FlockArgument

open Verity Verity.Game

variable {α : Type}

/-- `Ω` as the coins of the play of `s`: at each coin reached, what is left of `Ω` splits into the coin's value and the
rest. -/
def Draws : (g : Game α) → Strategy g → Type → Type 1
  | .ret _, _, _ => PUnit
  | .send _ k, s, Ω => Draws (k s.1) s.2 Ω
  | @Game.coin _ C _ _ k, s, Ω => (Ω' : Type) × Fintype Ω' × (Ω ≃ C × Ω') × ((c : C) → Draws (k c) (s c) Ω')

/-- The play's output at a point of `Ω`. -/
def Draws.out : (g : Game α) → (s : Strategy g) → {Ω : Type} → Draws g s Ω → Ω → α
  | .ret a, _, _, _, _ => a
  | .send _ k, s, _, d, ω => Draws.out (k s.1) s.2 d ω
  | @Game.coin _ C _ _ k, s, Ω, d, ω =>
    let d' : (Ω' : Type) × Fintype Ω' × (Ω ≃ C × Ω') × ((c : C) → Draws (k c) (s c) Ω') := d
    Draws.out (k (d'.2.2.1 ω).1) (s (d'.2.2.1 ω).1) (d'.2.2.2 (d'.2.2.1 ω).1) (d'.2.2.1 ω).2

/-- The mean of `f` of the output over a uniform point of `Ω` is the play's expectation. -/
theorem Draws.expect_out (f : α → ℝ) : ∀ (g : Game α) (s : Strategy g) {Ω : Type} [Fintype Ω] [Nonempty Ω]
    (d : Draws g s Ω), Claims.Ex (fun ω => f (Draws.out g s d ω)) = expect f g s
  | .ret a, _, Ω, _, _, _ => by
      simp [Draws.out, expect, Claims.Ex]
  | .send _ k, s, _, _, _, d => Draws.expect_out f (k s.1) s.2 d
  | @Game.coin _ C iF _ k, s, Ω, _, hΩ, d => by
      obtain ⟨Ω', iF', e, rest⟩ := d
      have : Nonempty Ω' := hΩ.map fun ω => (e ω).2
      show Claims.Ex (fun ω => f (Draws.out (k (e ω).1) (s (e ω).1) (rest (e ω).1) (e ω).2)) =
        (∑ c : C, expect f (k c) (s c)) / Fintype.card C
      rw [Claims.Bridge.Ex_equiv e fun x : C × Ω' => f (Draws.out (k x.1) (s x.1) (rest x.1) x.2), Claims.Ex_prod]
      simp only [Draws.expect_out f (k _) (s _) (rest _)]
      rfl

open Classical in
/-- The probability of an event of the output over a uniform point of `Ω` is the play's. -/
theorem Draws.pr_out (p : α → Prop) (g : Game α) (s : Strategy g) {Ω : Type} [Fintype Ω] [Nonempty Ω]
    (d : Draws g s Ω) : Claims.Pr (fun ω => p (Draws.out g s d ω)) = (prob p g s).toReal := by
  rw [prob_toReal, ← Draws.expect_out (ind p) g s d]
  exact (Claims.Ex_ind fun ω => p (Draws.out g s d ω)).symm

end FlockArgument
