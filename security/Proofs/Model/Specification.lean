module

public import Definitions.Model.Specification
public import Proofs.Core.Game.Union
public import Proofs.Model.Argument

/-!
# Protocol specifications and subprotocols: the proofs

A game runs itself (`Game.Extends.refl`), and a game that runs one that runs a third runs the third
(`Game.Extends.trans`). With rounds after a protocol, the protocol is still run (`Game.extends_beneath`), and so
are the rounds, at its transcript as their input (`Game.extends_after`). With rounds beside a protocol, in whatever
order the prover schedules the two, the protocol is still run (`Game.extends_beside`).

`Specified`: the run's value is at most its game's, which runs the subprotocol's, where the subprotocol's own
guarantee at every transcript beneath bounds it. `StackSound` is `Specified` at each subprotocol, by induction from
the last one applied: the protocol's game runs that subprotocol's game after the protocol beneath, which it still
runs.

Against the honest prover the transcript is `Specification.honestTranscript` at the random strings, so an event
that holds of it at every random string has probability 1 (`Specification.prob_honest`).

`StackSound_honest` is the rule at the subprotocol of one round, whose message is a bit that is its output and its
actual computation, due by the tick 1, applied to the protocol with no rounds: the rule's premises hold in the run
of that protocol alone, the verifier accepts the honest prover with probability 1, the set is not every
computation, and the same message received at the tick 2 is not accepted.
-/

@[expose] public section

namespace Verity

open scoped ENNReal

universe u v

namespace Game

variable {α β γ X : Type}

/-- A game runs itself, at no input. -/
theorem Extends.refl (p : Game α) : p.Extends p (fun _ => PUnit.unit) id := fun _ _ h => h PUnit.unit

/-- A game that runs a game that runs `p` runs `p`. -/
theorem Extends.trans {X₁ X₂ : Type} {r : Game γ} {q : Game β} {p : Game α} {i₁ : γ → X₁} {o₁ : γ → β}
    {i₂ : β → X₂} {o₂ : β → α} (h₁ : r.Extends q i₁ o₁) (h₂ : q.Extends p i₂ o₂) :
    r.Extends p (fun c => i₂ (o₁ c)) (fun c => o₂ (o₁ c)) :=
  fun Ev δ h => h₁ (fun _ b => Ev (i₂ b) (o₂ b)) δ fun _ => h₂ Ev δ h

/-- **Rounds after a protocol run their own game**, at the transcript before them as input. -/
theorem extends_after (g : Game X) (p : Game α) :
    (g.bind fun x => p.map fun a => (x, a)).Extends p Prod.fst Prod.snd := by
  intro Ev δ h
  refine Game.value_bind_le_of_forall g _ _ δ fun x => ?_
  rw [Game.value_map]
  exact h x

/-- **A protocol with rounds after it is still run.** The added rounds may read its whole transcript. -/
theorem extends_beneath (g : Game α) (f : α → Game β) :
    (g.bind fun a => (f a).map fun b => (a, b)).Extends g (fun _ => PUnit.unit) Prod.fst := by
  intro Ev δ h
  have h' := Game.value_bind_le g (fun a => (f a).map fun b => (a, b)) (fun x => Ev PUnit.unit x.1)
    (fun a => ¬ Ev PUnit.unit a) 0 fun a ha => by
      rw [Game.value_map]
      exact ((Game.value_congr (fun _ => iff_false_intro ha) (f a)).trans (Game.value_false _)).le
  have h'' : Game.value (fun x => Ev PUnit.unit x.1) (g.bind fun a => (f a).map fun b => (a, b)) ≤
      Game.value (Ev PUnit.unit) g := by simpa using h'
  exact h''.trans (h PUnit.unit)

/-- **A protocol with rounds beside it is still run**, in whatever order the prover schedules the two. -/
theorem extends_beside (p : Game α) (g : Game β) :
    (p.interleave g).Extends p (fun _ => PUnit.unit) Prod.fst := by
  intro Ev δ h
  have h' := Game.value_interleave_le (Ev PUnit.unit) (fun _ => True) p g
  refine (Game.value_mono (fun x hx => ⟨hx, trivial⟩) _).trans (h'.trans ?_)
  exact ((mul_le_mul' le_rfl (Game.value_le_one _ g)).trans (mul_one _).le).trans (h PUnit.unit)

end Game

namespace Specification

variable {PP X W : Type}

/-- The random strings of the rounds, `(r_1, …, r_n)`. -/
def Strings : {A B : Type} → Specification PP X W A B → Type
  | _, _, .done => PUnit
  | _, _, @round _ _ _ _ _ _ ΩV _ _ _ _ _ _ _ _ _ _ rest => ΩV × rest.Strings

/-- The honest prover's transcript at the random strings `rs`. -/
def honestTranscript : {A B : Type} → (S : Specification PP X W A B) → PP → X → W → (ℕ → ℕ) → A →
    S.Randomness → B → List ℕ → S.Strings → S.Transcript
  | _, _, .done, _, _, _, _, _, _, b, ts, _ => (b, ts)
  | _, _, @round _ _ _ _ _ _ _ _ _ _ _ _ _ P _ _ sentAt rest, pp, x, w, reached, a, ρ, b, ts, rs =>
    rest.honestTranscript pp x w (fun i => reached (i + 1)) (a, ρ.1, rs.1) ρ.2 (b, ⟨P pp x w a ρ.1, rs.1⟩)
      (stamp (stamp ts (reached 0)) (sentAt pp (stamp ts (reached 0)))) rs.2

/-- **Against the honest prover, an event of its transcript at every random string has probability 1.** -/
theorem prob_honest : ∀ {A B : Type} (S : Specification PP X W A B) (pp : PP) (x : X) (w : W) (reached : ℕ → ℕ)
    (a : A) (ρ : S.Randomness) (b : B) (ts : List ℕ) (Ev : S.Transcript → Prop),
    (∀ rs, Ev (S.honestTranscript pp x w reached a ρ b ts rs)) →
      Game.prob Ev (S.game pp b ts) (S.honest pp x w reached a ρ b ts) = 1
  | _, _, .done, _, _, _, _, _, _, b, ts, Ev, h => by
      have hb : Ev (b, ts) := h PUnit.unit
      simp [game, Game.prob, hb]
  | _, _, @round _ _ _ _ _ _ ΩV _ _ _ _ _ _ P _ _ sentAt rest, pp, x, w, reached, a, ρ, b, ts, Ev, h => by
      have hr : ∀ r : ΩV, Game.prob Ev
          (rest.game pp (b, ⟨P pp x w a ρ.1, r⟩)
            (stamp (stamp ts (reached 0)) (sentAt pp (stamp ts (reached 0)))))
          (rest.honest pp x w (fun i => reached (i + 1)) (a, ρ.1, r) ρ.2 (b, ⟨P pp x w a ρ.1, r⟩)
            (stamp (stamp ts (reached 0)) (sentAt pp (stamp ts (reached 0))))) = 1 :=
        fun r => prob_honest rest pp x w _ _ ρ.2 _ _ Ev fun rs => h (r, rs)
      simp only [game, honest, Game.prob, hr]
      exact Game.avg_const 1

end Specification

namespace SecurityProofs

theorem Specified : Guarantees.Specified := by
  intro PP X W α C K pp I view good hext hG hstep P
  have h := hext (fun x t => K.accepted pp x t ∧ ¬ good x t) (K.error pp) hG
  refine (Game.value_mono (fun a ha => ?_) (I.run P)).trans
    (((Game.value_against _ I.game (I.play P)).trans_le (Game.prob_le_value _ I.game (I.play P))).trans h)
  exact ⟨ha.1, fun hg => ha.2 (hstep P a hg)⟩

theorem StackSound : Guarantees.StackSound := by
  intro PP W T α C S pp
  induction S generalizing α with
  | none =>
    intro I view _ _
    exact enforces_all I [] fun p hp => absurd hp List.not_mem_nil
  | apply S K ih =>
    intro I view hext htied
    obtain ⟨hS, good, hG, hstep⟩ := htied
    have hK : (K.layer pp view).Enforces I :=
      Specified K pp I view good (hext.trans (Game.extends_after (S.game pp) (K.game pp))) hG hstep
    have hB := ih I (fun a => (view a).1)
      (hext.trans (Game.extends_beneath (S.game pp) fun _ => K.game pp)) hS
    have e : ((ProtocolCompiler.Stack.apply S K).layers pp).map (Layer.comap view) =
        (S.layers pp).map (Layer.comap fun a => (view a).1) ++ [K.layer pp view] := by
      show ((S.layers pp).map (Layer.comap Prod.fst) ++ [K.layer pp id]).map (Layer.comap view) = _
      rw [List.map_append, List.map_map]
      rfl
    rw [e]
    exact enforces_append I _ _ hB
      (enforces_all I [K.layer pp view] fun p hp => by rw [List.mem_singleton.1 hp]; exact hK)

/-- The subprotocol of one round whose message is a bit, its output that bit, due by the tick 1, with one random
string of one bit sent on receipt; its set is the computations that are the bit 1. -/
def bit : ProtocolCompiler PUnit PUnit PUnit Bool where
  spec := .round PUnit Bool Bool Bool (fun _ _ _ _ _ => true) (fun _ _ _ m => m) (fun _ _ => some 1)
    (fun _ ts => ts.getLastD 0) .done
  accepts o := o.1 = true
  enforced _ _ _ := {M | M = true}
  error _ := 0

/-- **The rule at the subprotocol of one bit**, applied to the protocol with no rounds. In the run of that
protocol alone, the actual computation the bit the prover sends: the run's game runs the protocol's, and the
subprotocol is sound in its own game and tied to the machines (`ProtocolCompiler.Stack.Tied`), where the message is 1.
The verifier accepts the honest prover, whose message reaches it at the tick 0, with probability 1; the set does not
hold the bit 0; and the bit 1 received at the tick 2 is not accepted. -/
theorem StackSound_honest :
    let S := (ProtocolCompiler.Stack.none (PP := PUnit) (W := PUnit) (C := Bool)).apply bit
    let I : Interaction.{0, 0} (PUnit × bit.spec.Transcript) Bool :=
      ⟨S.game PUnit.unit, (S.game PUnit.unit).Strategy, id, fun _ a => a.2.1.2.message⟩
    I.game.Extends (S.game PUnit.unit) (fun _ => PUnit.unit) id ∧ S.Tied PUnit.unit I id ∧
      Game.prob (bit.accepted PUnit.unit PUnit.unit) (bit.game PUnit.unit)
        (bit.spec.honest PUnit.unit PUnit.unit PUnit.unit (fun _ => 0) PUnit.unit (PUnit.unit, PUnit.unit)
          PUnit.unit []) = 1 ∧
      (∀ t, false ∉ bit.enforced PUnit.unit PUnit.unit t) ∧
      ∀ r, ¬ bit.accepted PUnit.unit PUnit.unit ((PUnit.unit, ⟨true, r⟩), [2, 2]) := by
  refine ⟨Game.Extends.refl _, ⟨trivial, fun _ t => t.1.2.message = true,
    fun _ => Verity.sound_of_imp _ fun _ h => h.1, fun _ _ h => h⟩, ?_, fun _ => by simp [bit], fun r h => ?_⟩
  · refine Specification.prob_honest _ _ _ _ _ _ _ _ _ _ fun _ => ⟨rfl, ?_⟩
    simp [bit, Specification.honestTranscript, Specification.onTime, Specification.stamp]
  · have := h.2
    simp [bit, Specification.onTime] at this

end SecurityProofs

end Verity
