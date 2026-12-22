import Proofs.Flock.Chain.Coins
import Definitions.Core.Uniform

/-!
# A uniform experiment as the coins of one play

The code's run is a deterministic function of uniform coins `Ω` fixed before the prover; a `Game` draws
its coins inside the tree. `Draws g s Ω` reads `Ω` as the coins of the play of the strategy `s`: at every
coin the play reaches, `Ω` is the coin's value and what is left, and what is left is read by the play
after that value. Coins the play never reaches stay in what is left, so `Ω` may hold more than the game
draws.

* `Draws.out`: the play's output at a point of `Ω`.
* `Draws.mean_out`, `Draws.pr_out`: a uniform point of `Ω` gives the play's distribution.
-/

set_option autoImplicit false

namespace FlockChain

open Verity Verity.Game

variable {α : Type}

/-- **`Ω` as the coins of the play of `s`**: at each coin the play reaches, a splitting of what is left of `Ω`
into the coin's value and the rest, and the rest read by the play after every value. -/
def Draws : (g : Game α) → Strategy g → Type → Type 1
  | .ret _, _, _ => PUnit
  | .send _ k, s, Ω => Draws (k s.1) s.2 Ω
  | @Game.coin _ C _ _ k, s, Ω => (Ω' : Type) × Fintype Ω' × (Ω ≃ C × Ω') × ((c : C) → Draws (k c) (s c) Ω')

/-- **The play's output at a point of `Ω`.** -/
def Draws.out : (g : Game α) → (s : Strategy g) → {Ω : Type} → Draws g s Ω → Ω → α
  | .ret a, _, _, _, _ => a
  | .send _ k, s, _, d, ω => Draws.out (k s.1) s.2 d ω
  | @Game.coin _ C _ _ k, s, Ω, d, ω =>
    let d' : (Ω' : Type) × Fintype Ω' × (Ω ≃ C × Ω') × ((c : C) → Draws (k c) (s c) Ω') := d
    Draws.out (k (d'.2.2.1 ω).1) (s (d'.2.2.1 ω).1) (d'.2.2.2 (d'.2.2.1 ω).1) (d'.2.2.1 ω).2

/-- **A uniform point of `Ω` gives the play's expectation.** -/
theorem Draws.mean_out (f : α → ℝ) : ∀ (g : Game α) (s : Strategy g) {Ω : Type} [Fintype Ω] [Nonempty Ω]
    (d : Draws g s Ω), mean (fun ω => f (Draws.out g s d ω)) = expect f g s
  | .ret a, _, Ω, _, _, _ => by
      simp [Draws.out, expect, mean]
  | .send _ k, s, _, _, _, d => Draws.mean_out f (k s.1) s.2 d
  | @Game.coin _ C iF _ k, s, Ω, _, hΩ, d => by
      obtain ⟨Ω', iF', e, rest⟩ := d
      have : Nonempty Ω' := hΩ.map fun ω => (e ω).2
      show mean (fun ω => f (Draws.out (k (e ω).1) (s (e ω).1) (rest (e ω).1) (e ω).2)) =
        (∑ c : C, expect f (k c) (s c)) / Fintype.card C
      rw [mean_equiv e fun x : C × Ω' => f (Draws.out (k x.1) (s x.1) (rest x.1) x.2), mean_prod]
      simp only [Draws.mean_out f (k _) (s _) (rest _)]
      rfl

theorem Pr_eq_mean {Ω : Type} [Fintype Ω] (p : Ω → Prop) : Claims.Pr p = mean (ind p) := by
  classical
  simp [Claims.Pr, Claims.prUniform, mean, ind, Finset.sum_boole]

theorem Pr_mono {Ω : Type} [Fintype Ω] {p q : Ω → Prop} (h : ∀ ω, p ω → q ω) : Claims.Pr p ≤ Claims.Pr q := by
  rw [Pr_eq_mean, Pr_eq_mean]
  exact mean_le fun ω => ind_le_ind (h ω)

/-- **A uniform point of `Ω` gives the play's probability.** -/
theorem Draws.pr_out (p : α → Prop) (g : Game α) (s : Strategy g) {Ω : Type} [Fintype Ω] [Nonempty Ω]
    (d : Draws g s Ω) : Claims.Pr (fun ω => p (Draws.out g s d ω)) = (prob p g s).toReal := by
  rw [Pr_eq_mean, prob_toReal, ← Draws.mean_out (ind p) g s d]
  rfl

end FlockChain
