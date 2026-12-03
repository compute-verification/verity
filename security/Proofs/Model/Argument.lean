module

public import Definitions.Model.Subprotocol
public import Proofs.Core.Game
public import Proofs.Core.Game.Draw
public import Proofs.Core.Game.Prob

/-!
# The security argument: the proofs

`Composed` is by induction on the list, with `SoundAnd` at each step; `Stands` is `SoundAnd` at the outer verdict
and "where the inner verdict accepts, the property holds"; `Sampled` is `SoundBind` over the commitment and, at the
sample's coin, the miss probability of the bad units beside the check's error; `Argument` is `Sound.mono`; and
`Passes` is the union bound for one strategy.
-/

@[expose] public section

namespace Verity.SecurityProofs

open scoped ENNReal

theorem Composed : Guarantees.Composed := by
  intro α C g world ps
  induction ps with
  | nil => exact fun _ => sound_of_imp g fun _ _ _ hp => absurd hp List.not_mem_nil
  | cons p ps ih =>
    intro h
    have h1 : Sound g (Subprotocol.all (p :: ps)).accept (fun a => world a ∈ p.property a) p.error :=
      (h p List.mem_cons_self).mono (fun a ha => ha p List.mem_cons_self) (fun _ ha => ha) le_rfl
    have h2 : Sound g (Subprotocol.all (p :: ps)).accept (fun a => world a ∈ (Subprotocol.all ps).property a)
        (Subprotocol.all ps).error :=
      (ih fun q hq => h q (List.mem_cons_of_mem _ hq)).mono (fun a ha q hq => ha q (List.mem_cons_of_mem _ hq))
        (fun _ ha => ha) le_rfl
    refine (SoundAnd g _ _ _ _ _ h1 h2).mono (fun _ ha => ha) (fun a ha q hq => ?_) (le_of_eq ?_)
    · rcases List.mem_cons.1 hq with rfl | hq
      · exact ha.1
      · exact ha.2 q hq
    · simp [Subprotocol.all]

theorem Stands : Guarantees.Stands := by
  intro α C g world p accept' κ hacc henf
  have h2 : Sound g accept' (fun a => p.accept a → world a ∈ p.property a) p.error :=
    (Game.value_mono (fun a ha => not_imp.1 ha.2) g).trans henf
  exact (SoundAnd g _ _ _ _ _ hacc h2).mono (fun _ h => h) (fun _ h => h.2 h.1) le_rfl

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
  intro α C g world p H B henf hex
  exact Sound.mono henf (fun _ h => h) (fun a hD hH => hex a _ hD hH) le_rfl

theorem Passes : Guarantees.Passes := by
  intro α C g honest ps η
  induction ps with
  | nil =>
    intro _
    have h := (Game.prob_mono (p := fun a => ¬ (Subprotocol.all ([] : List (Subprotocol α C))).accept a)
      (q := fun _ => False) (fun a ha => ha fun _ hp => absurd hp List.not_mem_nil) g honest).trans
      (Game.prob_false g honest).le
    simpa using h
  | cons p ps ih =>
    intro h
    have h1 := h p List.mem_cons_self
    have h2 := ih fun q hq => h q (List.mem_cons_of_mem _ hq)
    refine (Game.prob_mono (q := fun a => ¬ p.accept a ∨ ¬ (Subprotocol.all ps).accept a) (fun a ha => ?_) g
      honest).trans ((Game.prob_or_le _ _ g honest).trans ((add_le_add h1 h2).trans (le_of_eq ?_)))
    · by_contra hno
      obtain ⟨hp, hps⟩ := not_or.1 hno
      refine ha fun q hq => ?_
      rcases List.mem_cons.1 hq with rfl | hq
      · exact not_not.1 hp
      · exact not_not.1 hps q hq
    · simp

end Verity.SecurityProofs
