module

public import Definitions.Model.Goals
public import Proofs.Core.Game
public import Proofs.Core.Game.Flip
public import Proofs.Core.Game.Prob

/-!
# The security argument: the proofs

The run against a prover has the value of the prover's play (`Game.value_against`), so a claim about the
transcript that is sound against every strategy is sound against every prover (`Interaction.sound_run`), and at the
run of coins alone soundness for a set is soundness at the coins (`enforces_coins_iff`).

`Composed`, the composition claim, is `sound_stack` at the run against each prover, by induction on the stack
from its top with `SoundAnd` at each step: the layers beneath the top are sound for their sets, and the top for its
set among theirs. A layer that is sound alone is sound in every stack (`Layer.Enforces.soundOver`), so layers that
read nothing beneath them compose (`enforces_all`), and one whose set follows from the sets beneath it is sound on
them (`Layer.soundOver_of_subset`). A stack is built a layer at a time (`Layer.SoundOver.snoc`) or from two
stacks (`enforces_append`). `Composed_nontrivial` is a layer that is sound on the one beneath it and not alone.

`Stands` is `SoundAnd` at the outer verdict and "where the inner verdict accepts, the computation is in the set";
`Sampled` is `SoundBind` over the commitment and, at the sample's coin, the miss probability of the bad units
beside the check's error; `Fixed` is the run's value read at the prover's coins; `Played` is the run's
value read as the game's, at each value of the other parts' coins; `Attested` is the attester's honesty;
`Argument` is the set's soundness at the transcripts the verifier accepts, and `Secure` is `Composed` then
`Argument`; `Passes` is the union bound; and `Complete` is `Passes` at the honest prover of each value of its
randomness, averaged.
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

/-- **A claim about the output that is sound against every strategy is sound against every prover.** -/
theorem Interaction.sound_run {α : Type} {C : Type u} (I : Interaction.{u, v} α C) {verdict E : α → Prop} {δ : ℝ≥0∞}
    (h : Sound I.game verdict E δ) (P : I.Program) : Sound (I.run P) verdict E δ :=
  ((Game.value_against _ I.game (I.play P)).trans_le (Game.prob_le_value _ I.game (I.play P))).trans h

/-- **At the run of coins alone, soundness for a set is soundness at the coins.** -/
theorem enforces_coins_iff {Ω : Type} [Fintype Ω] [Nonempty Ω] {C : Type u} (world : Ω → C) (p : Layer Ω C) :
    p.Enforces (Interaction.coins Ω world) ↔
      Sound (Game.draw Ω) p.verdict (fun ω => world ω ∈ p.enforced ω) p.error :=
  ⟨fun h => h (), fun h _ => h⟩

/-- The attester whose record is what it observes, at every transcript of every prover. -/
def Interaction.Attester.ofEq {α : Type} {C : Type u} {R : Type*} (I : Interaction.{u, v} α C) (observes : C → R)
    (record : α → R) (h : ∀ P a, observes (I.circuit P a) = record a) : I.Attester observes where
  record := record
  honest P := by
    have h0 : (fun a => observes (I.circuit P a) ≠ record a) = fun _ => False :=
      funext fun a => by simp [h P a]
    rw [h0]
    exact Game.value_false _

namespace SecurityProofs

/-- **One layer on a stack, at one game**, for a computation `world a` at the output `a`: where the game is sound
for the stack's sets, and for the layer's set among them under the stack's verdict and its own, it is sound for
the sets of the stack with the layer on it, with the errors added. -/
theorem sound_snoc {α : Type} {C : Type u} (g : Game α) (world : α → C) (qs : List (Layer α C)) (p : Layer α C)
    (h1 : Sound g (Layer.all qs).verdict (fun a => world a ∈ (Layer.all qs).enforced a) (Layer.all qs).error)
    (h2 : Sound g (fun a => (Layer.all qs).verdict a ∧ p.verdict a)
      (fun a => world a ∈ (Layer.all qs).enforced a → world a ∈ p.enforced a) p.error) :
    Sound g (Layer.all (qs ++ [p])).verdict (fun a => world a ∈ (Layer.all (qs ++ [p])).enforced a)
      (Layer.all (qs ++ [p])).error := by
  have h1' : Sound g (Layer.all (qs ++ [p])).verdict (fun a => world a ∈ (Layer.all qs).enforced a)
      (Layer.all qs).error :=
    h1.mono (fun a ha q hq => ha q (List.mem_append_left _ hq)) (fun _ ha => ha) le_rfl
  have h2' : Sound g (Layer.all (qs ++ [p])).verdict
      (fun a => world a ∈ (Layer.all qs).enforced a → world a ∈ p.enforced a) p.error :=
    h2.mono
      (fun a ha => ⟨fun q hq => ha q (List.mem_append_left _ hq), ha p (List.mem_append_right _ List.mem_cons_self)⟩)
      (fun _ ha => ha) le_rfl
  refine (SoundAnd g _ _ _ _ _ h1' h2').mono (fun _ ha => ha) (fun a ha q hq => ?_) (le_of_eq ?_)
  · rcases List.mem_append.1 hq with hq | hq
    · exact ha.1 q hq
    · rw [List.mem_singleton.1 hq]
      exact ha.2 ha.1
  · simp [Layer.all]

/-- **The composition claim at one game**: where the game is sound for each layer's set among the sets before it
in `ps`, under its verdict and theirs, it is sound for all the sets under all the verdicts, with the errors
added. -/
theorem sound_stack {α : Type} {C : Type u} (g : Game α) (world : α → C) (ps : List (Layer α C))
    (h : ∀ below p above, ps = below ++ p :: above →
      Sound g (fun a => (Layer.all below).verdict a ∧ p.verdict a)
        (fun a => world a ∈ (Layer.all below).enforced a → world a ∈ p.enforced a) p.error) :
    Sound g (Layer.all ps).verdict (fun a => world a ∈ (Layer.all ps).enforced a) (Layer.all ps).error := by
  induction ps using List.reverseRecOn with
  | nil => exact Verity.sound_of_imp g fun _ _ _ hp => absurd hp List.not_mem_nil
  | append_singleton qs p ih =>
    exact sound_snoc g world qs p
      (ih fun below q above hq => h below q (above ++ [p]) (by rw [hq, List.append_assoc, List.cons_append]))
      (h qs p [] rfl)

theorem Composed : Guarantees.Composed := by
  intro α C I ps h P
  exact sound_stack (I.run P) (I.circuit P) ps fun below p above hps => h below p above hps P

end SecurityProofs

/-- **A layer the protocol is sound for alone is sound in every stack.** -/
theorem Layer.Enforces.soundOver {α : Type} {C : Type u} {I : Interaction.{u, v} α C} {p : Layer α C}
    (h : p.Enforces I) (below : List (Layer α C)) : p.SoundOver I below :=
  fun P => (h P).mono (fun _ ha => ha.2) (fun _ ha _ => ha) le_rfl

/-- **A layer whose set follows from the sets beneath it is sound on them**: where at every output it accepts, a
computation in every set of `below` is in its set. A policy on the declared circuit is one, with no error. -/
theorem Layer.soundOver_of_subset {α : Type} {C : Type u} (I : Interaction.{u, v} α C) (below : List (Layer α C))
    (p : Layer α C) (h : ∀ a, p.verdict a → (Layer.all below).enforced a ⊆ p.enforced a) : p.SoundOver I below :=
  fun P => (Verity.sound_of_imp (I.run P) (acc := fun a => (Layer.all below).verdict a ∧ p.verdict a)
    (E := fun a => I.circuit P a ∈ (Layer.all below).enforced a → I.circuit P a ∈ p.enforced a)
    fun a ha hM => h a ha.2 hM).trans bot_le

/-- **A sound layer on a stack the protocol is sound for**: the protocol is sound for the stack with the layer on
it. -/
theorem Layer.SoundOver.snoc {α : Type} {C : Type u} {I : Interaction.{u, v} α C} {qs : List (Layer α C)}
    {p : Layer α C} (hp : p.SoundOver I qs) (hq : (Layer.all qs).Enforces I) :
    (Layer.all (qs ++ [p])).Enforces I :=
  fun P => SecurityProofs.sound_snoc (I.run P) (I.circuit P) qs p (hq P) (hp P)

namespace SecurityProofs

/-- **Two stacks the protocol is sound for, it is sound for together.** -/
theorem enforces_append {α : Type} {C : Type u} (I : Interaction.{u, v} α C) (qs rs : List (Layer α C))
    (hq : (Layer.all qs).Enforces I) (hr : (Layer.all rs).Enforces I) : (Layer.all (qs ++ rs)).Enforces I :=
  fun P => (SoundAnd (I.run P) (Layer.all (qs ++ rs)).verdict _ _ _ _
    ((hq P).mono (fun a ha q hq => ha q (List.mem_append_left _ hq)) (fun _ h => h) le_rfl)
    ((hr P).mono (fun a ha q hq => ha q (List.mem_append_right _ hq)) (fun _ h => h) le_rfl)).mono
    (fun _ ha => ha) (fun a ha q hq => (List.mem_append.1 hq).elim (ha.1 q) (ha.2 q))
    (le_of_eq (by simp [Layer.all]))

/-- **Layers the protocol is sound for alone, it is sound for together**: the composition claim at layers that
read nothing beneath them. -/
theorem enforces_all {α : Type} {C : Type u} (I : Interaction.{u, v} α C) (ps : List (Layer α C))
    (h : ∀ p ∈ ps, p.Enforces I) : (Layer.all ps).Enforces I :=
  Composed I ps fun below p above hps =>
    (h p (by rw [hps]; exact List.mem_append_right _ List.mem_cons_self)).soundOver below

/-- **A layer that is sound on the one beneath it and not alone.** One fair coin `ω`, and the computation is `ω`.
The layer beneath accepts at `ω = true` and its set is `{true}`; the layer on it accepts every output, with the
same set and no error. On the layer beneath it is sound; alone the verifier accepts while the computation is
outside its set with probability a half. -/
theorem Composed_nontrivial :
    let I := Interaction.coins Bool id
    let beneath : Layer Bool Bool := ⟨fun ω => ω = true, fun _ => {true}, 0⟩
    let p : Layer Bool Bool := ⟨fun _ => True, fun _ => {true}, 0⟩
    beneath.Enforces I ∧ p.SoundOver I [beneath] ∧ ¬ p.Enforces I := by
  intro I beneath p
  refine ⟨fun _ => Verity.sound_of_imp _ fun a ha => ha, ?_, fun h => ?_⟩
  · exact Layer.soundOver_of_subset I [beneath] p fun a _ M hM => hM beneath List.mem_cons_self
  · have h0 := sound_flip_iff.1 ((enforces_coins_iff _ _).1 h)
    simp [Game.prCoin, Game.avg, p] at h0

theorem Stands : Guarantees.Stands := by
  intro α C I p verdict' κ hacc henf P
  have h2 : Sound (I.run P) verdict' (fun a => p.verdict a → I.circuit P a ∈ p.enforced a) p.error :=
    (Game.value_mono (fun a ha => not_imp.1 ha.2) (I.run P)).trans (henf P)
  exact (SoundAnd (I.run P) _ _ _ _ _ (hacc P) h2).mono (fun _ h => h) (fun _ h => h.2 h.1) le_rfl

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

theorem Attested : Guarantees.Attested := by
  intro α C R I observes A verdict P
  exact (Game.value_mono (fun a ha h => ha.2 h) (I.run P)).trans (A.honest P).le

theorem Argument : Guarantees.Argument := by
  intro α C I p H B henf hex P
  exact (Game.value_mono (fun a ha => ⟨ha.1, fun hE => ha.2 (hex a ha.1 _ hE)⟩) (I.run P)).trans (henf P)

theorem Secure : Guarantees.Secure := by
  intro α C I pp h hex
  exact Argument I pp.protocol pp.feasible pp.prohibited (Composed I pp.enabled h) hex

/-- The protocol is sound for a finite family of layers as one, where it is for each. -/
theorem enforces_over {α ι : Type} {C : Type u} [Fintype ι] (I : Interaction.{u, v} α C) (p : ι → Layer α C)
    (h : ∀ k, (p k).Enforces I) : (Layer.over p).Enforces I := by
  classical
  intro P
  refine (enforces_all I (Finset.univ.toList.map p) (fun q hq => ?_) P).mono (fun a ha q hq => ?_)
    (fun a ha k => ha _ (List.mem_map.2 ⟨k, Finset.mem_toList.2 (Finset.mem_univ k), rfl⟩)) (le_of_eq ?_)
  · obtain ⟨k, -, rfl⟩ := List.mem_map.1 hq
    exact h k
  · obtain ⟨k, -, rfl⟩ := List.mem_map.1 hq
    exact ha k
  · change ((Finset.univ.toList.map p).map (·.error)).sum = ∑ k, (p k).error
    rw [List.map_map, Finset.sum_map_toList]
    rfl

end SecurityProofs

/-- The protocol is sound for a layer with a check added, where it is for the layer. -/
theorem Layer.Enforces.check {α : Type} {C : Type u} {I : Interaction.{u, v} α C} {p : Layer α C}
    (h : p.Enforces I) (ok : α → Prop) : (p.check ok).Enforces I :=
  fun P => (h P).mono (fun _ ha => ha.1) (fun _ ha => ha) le_rfl

/-- A stack of layers the protocol is sound for alone is a stack of sound layers. -/
theorem Layer.soundIn_of_enforces {α : Type} {C : Type u} {I : Interaction.{u, v} α C} {ps : List (Layer α C)}
    (h : ∀ p ∈ ps, p.Enforces I) : Layer.SoundIn ps I :=
  fun below p above e => (h p (by rw [e]; simp)).soundOver below

/-- A stack of sound layers with a layer sound on it. -/
theorem Layer.SoundIn.snoc {α : Type} {C : Type u} {I : Interaction.{u, v} α C} {ps : List (Layer α C)}
    {q : Layer α C} (h : Layer.SoundIn ps I) (hq : q.SoundOver I ps) : Layer.SoundIn (ps ++ [q]) I := by
  intro below p above e
  rcases List.append_eq_append_iff.1 e with ⟨a', rfl, e'⟩ | ⟨c', rfl, e'⟩
  · cases a' with
    | nil =>
      simp only [List.nil_append, List.cons.injEq] at e'
      obtain ⟨rfl, -⟩ := e'
      simpa using hq
    | cons x a'' => simp at e'
  · cases c' with
    | nil =>
      simp only [List.nil_append, List.cons.injEq] at e'
      obtain ⟨rfl, -⟩ := e'
      simpa using hq
    | cons x c'' =>
      simp only [List.cons_append, List.cons.injEq] at e'
      obtain ⟨rfl, -⟩ := e'
      exact h below p c'' rfl

/-- A stack of sound layers with layers the protocol is sound for alone. -/
theorem Layer.SoundIn.append {α : Type} {C : Type u} {I : Interaction.{u, v} α C} {ps qs : List (Layer α C)}
    (h : Layer.SoundIn ps I) (hq : ∀ q ∈ qs, q.Enforces I) : Layer.SoundIn (ps ++ qs) I := by
  intro below p above e
  rcases List.append_eq_append_iff.1 e with ⟨a', rfl, e'⟩ | ⟨c', rfl, e'⟩
  · exact (hq p (by rw [e']; simp)).soundOver _
  · cases c' with
    | nil =>
      have e'' : qs = p :: above := by simpa using e'.symm
      exact (hq p (by rw [e'']; exact List.mem_cons_self)).soundOver _
    | cons x c'' =>
      simp only [List.cons_append, List.cons.injEq] at e'
      obtain ⟨rfl, -⟩ := e'
      exact h below p c'' rfl

namespace SecurityProofs

theorem Passes : Guarantees.Passes := by
  intro α C I P ps η
  unfold Layer.Accepts
  induction ps with
  | nil =>
    intro _
    have h := (Game.value_mono (p := fun a => ¬ (Layer.all ([] : List (Layer α C))).verdict a)
      (q := fun _ => False) (fun a ha => ha fun _ hp => absurd hp List.not_mem_nil) (I.run P)).trans
      (Game.value_false (I.run P)).le
    simpa using h
  | cons p ps ih =>
    intro h
    have h1 := h p List.mem_cons_self
    have h2 := ih fun q hq => h q (List.mem_cons_of_mem _ hq)
    refine (Game.value_mono (q := fun a => ¬ p.verdict a ∨ ¬ (Layer.all ps).verdict a) (fun a ha => ?_)
      (I.run P)).trans ((Game.value_or_le _ _ (I.run P)).trans ((add_le_add h1 h2).trans (le_of_eq ?_)))
    · by_contra hno
      obtain ⟨hp, hps⟩ := not_or.1 hno
      refine ha fun q hq => ?_
      rcases List.mem_cons.1 hq with rfl | hq
      · exact not_not.1 hp
      · exact not_not.1 hps q hq
    · simp

/-- An average of a list's sum is the sum of the averages. -/
theorem avg_list_sum {C : Type} {ι : Type*} [Fintype C] (l : List ι) (f : ι → C → ℝ≥0∞) :
    Game.avg (fun c => (l.map fun i => f i c).sum) = (l.map fun i => Game.avg (f i)).sum := by
  induction l with
  | nil => simp [Game.avg]
  | cons i l ih => simp only [List.map_cons, List.sum_cons, Game.avg_add, ih]

theorem Complete : Guarantees.Complete := by
  intro α C W ΩP _ I honest ps η h w
  let rej : Layer α C → ΩP → ℝ≥0∞ := fun p ρ => Game.value (fun a => ¬ p.verdict a) (I.run (honest w ρ))
  have h1 : ∀ ρ, rej (Layer.all ps) ρ ≤ (ps.map fun p => rej p ρ).sum := fun ρ =>
    Passes I (honest w ρ) ps (fun p => rej p ρ) fun p _ => le_rfl
  refine (Game.avg_mono h1).trans ((avg_list_sum ps rej).le.trans ?_)
  exact List.sum_le_sum fun p hp => h p hp w

end SecurityProofs

end Verity
