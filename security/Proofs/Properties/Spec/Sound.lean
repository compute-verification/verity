module

public import Properties.Spec.Sound
public import Proofs.Properties.Spec.Game
public import Proofs.Core.Game.Prob

/-!
# A spec's soundness over its game: the proofs

`soundFor_iff` reads `Spec.SoundFor` as a bound on `Game.prob` of the game against the prover's strategy, and
`soundEnforces` is `SoundEnforces`: the layer's claim holds wherever `G` does. `secure_of_soundFor` then gives the
model's security at the spec's layer through `secureAt`.

Toward `AllSoundFor`: `prob_gameOf_le` bounds the game from a state by its bound at the first state the run reaches at
which a condition holds, the game before it fixed (`prob_bind_le_of`, `prob_flips_bind_le`, `prob_after_le`); and a
message the prover sends to no one is held by no other party and is not in a log's result (`of_push_alone`,
`shared_push_alone`), which is how a prover against one entry spends a step it does not share.
-/

@[expose] public section

namespace Core.Spec

open Verity (Game)
open scoped ENNReal

theorem soundFor_iff (S : Spec) (pp : S.Params) (x : S.Statement) (device : Party → Nat → Capabilities) (fuel : Nat)
    (G : Run → Prop) (δ : ℝ≥0∞) :
    S.SoundFor pp x device fuel G δ ↔
      ∀ P : Prover, Game.prob (fun run => run.bit = true ∧ ¬ G run) (S.game pp x device fuel)
        (S.play pp x device fuel P) ≤ δ := by
  simp only [SoundFor, Verity.Sound, Verity.Game.value_against]

theorem soundEnforces : SoundEnforces := by
  intro S pp x device fuel C circuit enforced G δ hS hG P
  exact le_trans (Verity.Game.value_mono (fun run h => ⟨h.1, fun hGr => h.2 (hG P run hGr)⟩) _) (hS P)

/-- **A sound spec is secure** at its layer, where no feasible computation the layer's set holds at an accepted run is
prohibited. -/
theorem secure_of_soundFor (S : Spec) (pp : S.Params) (x : S.Statement) (device : Party → Nat → Capabilities) (fuel : Nat)
    {C : Type} (circuit : Prover → Run → C) (enforced : Run → Set C) (G : Run → Prop) (δ : ℝ≥0∞)
    (feasible : Set C) (prohibited : Run → Set C) (hS : S.SoundFor pp x device fuel G δ)
    (hG : ∀ P run, G run → circuit P run ∈ enforced run)
    (hex : ∀ run, run.bit = true → ∀ M ∈ enforced run, M ∈ feasible → M ∉ prohibited run) :
    Verity.Parameters.Secure ⟨[Spec.layer enforced δ], feasible, prohibited⟩
      (S.interactionOf pp x device fuel circuit) :=
  secureAt S pp x device fuel circuit enforced δ feasible prohibited
    (soundEnforces S pp x device fuel circuit enforced G δ hS hG) hex

/-- **A game followed by games each bounded is bounded**: whatever `g` ends with, the event has probability at most
`δ` in the game that follows, so it has at most `δ` in the two played in a row. -/
theorem prob_bind_le_of {α β : Type} (f : α → Game β) (p : β → Prop) (δ : ℝ≥0∞) (t : (a : α) → (f a).Strategy)
    (h : ∀ a, Game.prob p (f a) (t a) ≤ δ) :
    ∀ (g : Game α) (s : g.Strategy), Game.prob p (g.bind f) (Game.Strategy.bind g f s t) ≤ δ
  | .ret a, _ => h a
  | .send _ k, s => prob_bind_le_of f p δ t h (k s.1) s.2
  | @Game.coin _ C _ _ k, s => by
    show Game.avg (fun c => Game.prob p ((k c).bind f) (Game.Strategy.bind (k c) f (s c) t)) ≤ δ
    calc Game.avg (fun c => Game.prob p ((k c).bind f) (Game.Strategy.bind (k c) f (s c) t))
        ≤ Game.avg (fun _ : C => δ) := Verity.Game.avg_mono fun c => prob_bind_le_of f p δ t h (k c) (s c)
      _ = δ := Verity.Game.avg_const δ

/-- The coins of a step, then games each bounded, are bounded. -/
theorem prob_flips_bind_le (move : Party → (Nat → Option ByteArray) → Move)
    (f : (Party → Nat → Option ByteArray) → Game Run) (t : (r : _) → (f r).Strategy) (Ev : Run → Prop) (δ : ℝ≥0∞)
    (h : ∀ r, Game.prob Ev (f r) (t r) ≤ δ) (ps : List Party) (r₀ : Party → Nat → Option ByteArray) :
    Game.prob Ev ((flips move ps r₀).bind f) (Game.Strategy.bind _ f (flipsStrategy move ps r₀) t) ≤ δ :=
  prob_bind_le_of f Ev δ t h _ _

theorem prob_after_le (g : Run → Game Run) (s : (run : Run) → (g run).Strategy) (Ev : Run → Prop) (δ : ℝ≥0∞)
    (o : Run ⊕ Run) (h₁ : ∀ r, o = .inl r → ¬ Ev r) (h₂ : ∀ r, o = .inr r → Game.prob Ev (g r) (s r) ≤ δ) :
    Game.prob Ev (after g o) (afterStrategy g s o) ≤ δ := by
  cases o with
  | inl r => simp [after, afterStrategy, Game.prob, h₁ r rfl]
  | inr r => exact h₂ r rfl

section Loop

variable {W : Type} (parties : List Party) (alg : (p : Party) → p.Reads W → Algorithm)
  (device : Party → Nat → Capabilities)

/-- **The game conditioned on the first state at which `stop` holds**: where from every such state the prover `P`'s
game has the event with probability at most `δ`, and no run the game holds or ends with before such a state has the
event, the game from any state has it with probability at most `δ`. What comes before that state is fixed in the bound
at it. -/
theorem prob_gameOf_le (P : Prover) (stop : State → Prop) (Ev : Run → Prop) (δ : ℝ≥0∞)
    (hstop : ∀ fuel st, stop st →
      Game.prob Ev (gameOf parties alg device fuel st) (playOf parties alg device P fuel st) ≤ δ)
    (hrun : ∀ st, ¬ stop st → ¬ Ev st.run)
    (hend : ∀ st (turn : Turn) (r : Party → Nat → Option ByteArray) run, ¬ stop st →
      step (sendAt device st turn) turn.first (parties.map fun p => (p, moveAt alg device st turn (r p) p)) st.run
        = .inl run → ¬ Ev run) :
    ∀ fuel st, Game.prob Ev (gameOf parties alg device fuel st) (playOf parties alg device P fuel st) ≤ δ
  | 0, st => by
    by_cases hs : stop st
    · exact hstop 0 st hs
    · simp [gameOf, playOf, Game.prob, hrun st hs]
  | fuel + 1, st => by
    by_cases hs : stop st
    · exact hstop _ st hs
    let turn := P.turn device st
    show Game.prob Ev ((flips (fun p r => moveAt alg device st turn r p) (parties.eraseDups.filter (· != Party.prover))
        fun _ _ => none).bind _) (Game.Strategy.bind _ _ (flipsStrategy _ _ _) _) ≤ δ
    refine prob_flips_bind_le _ _ _ Ev δ (fun r => ?_) _ _
    exact prob_after_le _ _ Ev δ _ (fun run h => hend st turn r run hs h)
      (fun run _ => (Verity.Game.avg_mono fun c => prob_gameOf_le P stop Ev δ hstop hrun hend fuel _).trans
        (Verity.Game.avg_const δ).le)

end Loop

/-- **A message the prover sends to no one is held by no other party.** -/
theorem of_push_alone (log : Log) (e : Entry) (p : Party) (hs : e.sender = .prover)
    (hr : ∀ q ∈ e.receivers, q = .prover) (hp : p ≠ .prover) : Log.of (log.push e) p = Log.of log p := by
  have hc : e.receivers.contains p = false := by
    rcases hrc : e.receivers.contains p with _ | _
    · rfl
    · exact absurd (hr p (by simpa using hrc)) hp
  have hne : (e.sender == p) = false := by
    rw [hs]
    cases p <;> simp_all
  unfold Log.of
  rw [Array.filter_push]
  simp only [hne, hc, Bool.or_false, Bool.false_eq_true, ite_false]

/-- **A message the prover sends to no one is not in a log's result.** -/
theorem shared_push_alone (log : Log) (e : Entry) (hs : e.sender = .prover) (hr : ∀ q ∈ e.receivers, q = .prover) :
    shared (log.push e) = shared log := by
  have hany : e.receivers.any (· != .prover) = false := by
    rw [List.any_eq_false]
    intro q hq
    simp [hr q hq]
  simp [shared, hs, hany]

end Core.Spec
