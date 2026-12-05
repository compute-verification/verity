module

public import Definitions.Model.Goals
public import Proofs.Core.Game
public import Proofs.Core.Game.Flip
public import Proofs.Core.Game.Prob

/-!
# The security argument: the proofs

The run against a program has the value of the program's play (`Game.value_against`), so a claim about the output
that is sound against every strategy is sound against every program (`Interaction.sound_run`), and at the run of
coins alone enforcing a set is soundness at the coins (`enforces_coins_iff`). `Composed` is `sound_all`, by
induction on the list with `SoundAnd` at each step, at the run against each program; `Stands` is `SoundAnd` at the
outer verdict and "where the inner verdict accepts, the circuit is in the set"; `Sampled` is `SoundBind` over the
commitment and, at the sample's coin, the miss probability of the bad units beside the check's error; `Fixed` is
the run's value read at the program's coins; `Played` is the run's value read as the game's, at each value of the
other parts' coins; `Argument` is `Sound.mono`; and `Passes` is the union bound.
-/

@[expose] public section

namespace Verity

open scoped ENNReal

universe u v

/-- The game against a strategy has the value of the strategy's play. -/
theorem Game.value_against {α : Type} (p : α → Prop) :
    ∀ (g : Game α) (s : g.Strategy), Game.value p (g.against s) = Game.prob p g s
  | .ret _, _ => rfl
  | .send _ k, s => Game.value_against p (k s.1) s.2
  | @Game.coin _ C _ _ k, s => by
      simp only [Game.against, Game.value, Game.prob]
      exact Finset.sum_congr rfl fun c _ => by rw [Game.value_against p (k c) (s c)]

/-- **A claim about the output that is sound against every strategy is sound against every program.** -/
theorem Interaction.sound_run {α : Type} {C : Type u} (I : Interaction.{u, v} α C) {verdict E : α → Prop} {δ : ℝ≥0∞}
    (h : Sound I.game verdict E δ) (P : I.Program) : Sound (I.run P) verdict E δ :=
  ((Game.value_against _ I.game (I.play P)).trans_le (Game.prob_le_value _ I.game (I.play P))).trans h

/-- **At the run of coins alone, enforcing a set is soundness at the coins.** -/
theorem enforces_coins_iff {Ω : Type} [Fintype Ω] [Nonempty Ω] {C : Type u} (world : Ω → C) (p : Narrowing Ω C) :
    p.Enforces (Interaction.coins Ω world) ↔
      Sound (Game.draw Ω) p.verdict (fun ω => world ω ∈ p.enforced ω) p.error :=
  ⟨fun h => h (), fun h _ => h⟩

namespace SecurityProofs

/-- **`Composed` at one game**, for a circuit `world a` at the output `a`: where the game is sound for each
subprotocol's set under its verdict, it is sound for all of them under all the verdicts, with the errors added. -/
theorem sound_all {α : Type} {C : Type u} (g : Game α) (world : α → C) (ps : List (Narrowing α C))
    (h : ∀ p ∈ ps, Sound g p.verdict (fun a => world a ∈ p.enforced a) p.error) :
    Sound g (Narrowing.all ps).verdict (fun a => world a ∈ (Narrowing.all ps).enforced a)
      (Narrowing.all ps).error := by
  induction ps with
  | nil => exact Verity.sound_of_imp g fun _ _ _ hp => absurd hp List.not_mem_nil
  | cons p ps ih =>
    have h1 : Sound g (Narrowing.all (p :: ps)).verdict (fun a => world a ∈ p.enforced a) p.error :=
      (h p List.mem_cons_self).mono (fun a ha => ha p List.mem_cons_self) (fun _ ha => ha) le_rfl
    have h2 : Sound g (Narrowing.all (p :: ps)).verdict (fun a => world a ∈ (Narrowing.all ps).enforced a)
        (Narrowing.all ps).error :=
      (ih fun q hq => h q (List.mem_cons_of_mem _ hq)).mono (fun a ha q hq => ha q (List.mem_cons_of_mem _ hq))
        (fun _ ha => ha) le_rfl
    refine (SoundAnd g _ _ _ _ _ h1 h2).mono (fun _ ha => ha) (fun a ha q hq => ?_) (le_of_eq ?_)
    · rcases List.mem_cons.1 hq with rfl | hq
      · exact ha.1
      · exact ha.2 q hq
    · simp [Narrowing.all]

theorem Composed : Guarantees.Composed := by
  intro α C I ps h P
  exact sound_all (I.run P) (I.circuit P) ps fun p hp => h p hp P

theorem Stands : Guarantees.Stands := by
  intro α C I p verdict' κ hacc henf P
  have h2 : Sound (I.run P) verdict' (fun a => p.verdict a → I.circuit P a ∈ p.enforced a) p.error :=
    (Game.value_mono (fun a ha => not_imp.1 ha.2) (I.run P)).trans (henf P)
  exact (SoundAnd (I.run P) _ _ _ _ _ (hacc P) h2).mono (fun _ h => h) (fun _ h => h.2 h.1) le_rfl

theorem Thresholded : Guarantees.Thresholded := by
  intro α C I p ok D henf hD P
  exact (Game.value_mono (fun a ha => ⟨ha.1.1, fun hM => ha.2 (hD a ha.1.2 hM)⟩) (I.run P)).trans (henf P)

theorem Fixed : Guarantees.Fixed := by
  intro α C I p h P
  obtain ⟨Ω, _, _, out, hat, henf⟩ := h P
  exact (hat _).trans_le ((enforces_coins_iff _ _).1 henf)

theorem Played : Guarantees.Played := by
  intro α β Adv C I G strat K accept S good p h hG hS P
  obtain ⟨Ξ, _, _, A, out, hrun, hA⟩ := h P
  change Game.value (fun a => p.verdict a ∧ ¬ I.circuit P a ∈ p.enforced a) (I.run P) ≤ _
  rw [hrun]
  refine (Game.avg_mono fun ξ => ?_).trans (Game.avg_const _).le
  refine (Game.prob_mono (fun o ho => ?_) _ _).trans (hG (A ξ) (hA ξ).1)
  exact ⟨((hA ξ).2 o).1 ho.1, fun hg => ho.2 (hS _ _ _ hg ((hA ξ).2 o).2)⟩

theorem Sampled : Guarantees.Sampled := by
  intro α β U g L check accept bad ε h δ
  refine SoundBind g _ _ _ _ fun a => ?_
  by_cases hδ : δ < L.missProb (bad a)
  · refine le_trans ?_ (zero_le (a := δ + ε))
    have h0 := Game.value_coin_le (fun x : α × L.Ω × β => accept x.1 x.2.1 x.2.2 ∧ ¬ δ < L.missProb (bad x.1)) L.Ω
      (fun ω => (check a ω).map fun b => (a, ω, b)) (fun _ => False) 0 0 Game.prCoin_false.le fun ω _ => by
        rw [Game.value_map]
        exact (Game.value_mono (q := fun _ => False) (fun b hb => hb.2 hδ) _).trans (Game.value_false _).le
    simpa using h0
  · refine Game.value_coin_le _ L.Ω _ (fun ω => Disjoint (L.draw ω) (bad a)) δ ε (not_lt.1 hδ) fun ω hω => ?_
    rw [Game.value_map]
    exact (Game.value_mono (fun b hb => ⟨hb.1, hω⟩) _).trans (h a ω)

theorem Argument : Guarantees.Argument := by
  intro α C I p H B henf hex P
  exact Sound.mono (henf P) (fun _ h => h) (fun a hD hH => hex a _ hD hH) le_rfl

theorem Passes : Guarantees.Passes := by
  intro α C I P ps η
  unfold Narrowing.Accepts
  induction ps with
  | nil =>
    intro _
    have h := (Game.value_mono (p := fun a => ¬ (Narrowing.all ([] : List (Narrowing α C))).verdict a)
      (q := fun _ => False) (fun a ha => ha fun _ hp => absurd hp List.not_mem_nil) (I.run P)).trans
      (Game.value_false (I.run P)).le
    simpa using h
  | cons p ps ih =>
    intro h
    have h1 := h p List.mem_cons_self
    have h2 := ih fun q hq => h q (List.mem_cons_of_mem _ hq)
    refine (Game.value_mono (q := fun a => ¬ p.verdict a ∨ ¬ (Narrowing.all ps).verdict a) (fun a ha => ?_)
      (I.run P)).trans ((Game.value_or_le _ _ (I.run P)).trans ((add_le_add h1 h2).trans (le_of_eq ?_)))
    · by_contra hno
      obtain ⟨hp, hps⟩ := not_or.1 hno
      refine ha fun q hq => ?_
      rcases List.mem_cons.1 hq with rfl | hq
      · exact not_not.1 hp
      · exact not_not.1 hps q hq
    · simp

end SecurityProofs

end Verity
