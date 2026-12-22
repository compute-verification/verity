import Proofs.Core.Game.Play
import security.Proofs.Argument

/-!
# A game as an argument, at one statement

`Verity.Security.Sound` and `Verity.Security.KnowledgeSound` (`experimental/security/Definitions`) read at one
`Game`: the prover is a strategy, the honest verifier is its coins (`Game.Coins`), a run is `Game.play`, and
the probability is over the strategy's plays (`Game.prPlay`, `Game.prRuns`).

`SoundAt` and `KnowledgeSoundAt` fix the statement with the game: the argument's statement type is `Unit`.
A theorem that proves one of them for every game of a family proves it at each statement of the family, with
an extractor that may depend on the statement and a prover chosen after it. Neither is the property
quantified over statements inside, whose prover, coins and extractor are each one object for all statements;
`Security.KnowledgeSound.family` builds that one from `KnowledgeSoundAt` at every statement.

* `Extractor.rerunAll`: the extractor that reruns on each of its seed's `K` coins and answers from the
  transcripts.
* `KnowledgeSoundAt.of_expectN`: knowledge soundness from a bound on `K` independent runs and a fresh one,
  the form a rewinding argument proves.
* `SoundAt.mono`, `KnowledgeSoundAt.filterMap`, `KnowledgeSoundAt.map`: a second statement or relation read
  through the first, at the same error.
-/

set_option autoImplicit false

namespace Verity.Security.Extractor

variable {Coins Transcript Witness : Type}

/-- Rerun on each of `K` coins in order, then answer from the transcripts in that order. -/
def rerunAll : (K : ℕ) → (Fin K → Coins) → (List Transcript → Option Witness) →
    Extractor Coins Transcript Witness
  | 0, _, f => .output (f [])
  | K + 1, cs, f => .rerun (cs 0) fun t => rerunAll K (fun i => cs i.succ) fun ts => f (t :: ts)

theorem extract_rerunAll (oracle : Coins → Transcript) :
    ∀ (K : ℕ) (cs : Fin K → Coins) (f : List Transcript → Option Witness),
    (rerunAll K cs f).extract oracle = f (List.ofFn fun i => oracle (cs i))
  | 0, _, _ => rfl
  | K + 1, cs, f => by
      simp only [rerunAll, extract, List.ofFn_succ]
      exact extract_rerunAll oracle K _ _

theorem reruns_rerunAll (oracle : Coins → Transcript) :
    ∀ (K : ℕ) (cs : Fin K → Coins) (f : List Transcript → Option Witness),
    (rerunAll K cs f).reruns oracle = K
  | 0, _, _ => rfl
  | K + 1, cs, f => by
      simp only [rerunAll, reruns]
      rw [reruns_rerunAll oracle K]

end Verity.Security.Extractor

namespace Verity.Game

open Security

variable {α W : Type}

/-- **Soundness of the game `g` at one statement and one strategy `σ`**: over one play of `σ`, the output is
accepted while the statement is prohibited with probability at most `ε`. -/
abbrev SoundAt {Statement : Type} (g : Game α) (σ : Strategy g) (accepts : α → Prop) (statement : Statement)
    (prohibited : Statement → Prop) (ε : ℝ) : Prop :=
  Security.Sound (fun c : Coins g => accepts (play g σ c)) (fun _ => statement) prohibited
    fun ev => prPlay g σ ev ≤ ε

variable {Statement Statement' : Type} {g : Game α} {σ : Strategy g} {accepts : α → Prop} {statement : Statement}
  {statement' : Statement'} {prohibited : Statement → Prop} {prohibited' : Statement' → Prop} {ε : ℝ}

/-- Soundness for a second statement that is prohibited only where the first is. -/
theorem SoundAt.mono (h : SoundAt g σ accepts statement prohibited ε)
    (himp : prohibited' statement' → prohibited statement) : SoundAt g σ accepts statement' prohibited' ε :=
  (prPlay_mono fun _ hc => ⟨hc.1, himp hc.2⟩).trans h

/-- At a prohibited statement, the strategy is accepted with probability at most the error. -/
theorem SoundAt.expect_le (h : SoundAt g σ accepts statement prohibited ε) (hp : prohibited statement) :
    expect (ind accepts) g σ ≤ ε :=
  (prPlay_out g σ accepts).symm.trans_le ((prPlay_mono fun _ ha => ⟨ha, hp⟩).trans h)

/-- **Knowledge soundness of the game `g` at one statement**, for the witnesses in `R`: one extractor of
exactly `K` reruns such that, for every strategy `σ`, over a fresh play of `σ` and a seed of `K` more, the
output is accepted while the extractor returns no witness in `R` with probability at most `ε σ`. -/
abbrev KnowledgeSoundAt (g : Game α) (accepts : α → Prop) (R : W → Prop) (K : ℕ) (ε : Strategy g → ℝ) :
    Prop :=
  Security.KnowledgeSound (Statement := Unit) (Prover := Strategy g) (Seed := Fin K → Coins g)
    (fun _ => R) id (fun σ c _ => play g σ c) (fun _ => accepts)
    (fun extractor => ∀ x seed oracle, (extractor x seed).reruns oracle = K)
    fun σ _ ev => prRuns g σ K ev ≤ ε σ

open Classical in
/-- **Knowledge soundness from a bound on `K` independent runs and a fresh one.** The extractor reruns on its
seed and returns `answer` of the transcripts. `miss σ bs a` is an event of the reruns' outputs `bs` and the
fresh output `a` that holds wherever `a` is accepted and `answer bs` is no witness in `R`; the bound is on
its probability. -/
theorem KnowledgeSoundAt.of_expectN (g : Game α) (accepts : α → Prop) (R : W → Prop) (K : ℕ)
    (answer : List α → Option W) (miss : Strategy g → List α → α → Prop) (ε : Strategy g → ℝ)
    (hanswer : ∀ σ (seed : Fin K → Coins g) a, accepts a →
      ¬ miss σ (List.ofFn fun i => play g σ (seed i)) a →
      ∃ w, answer (List.ofFn fun i => play g σ (seed i)) = some w ∧ R w)
    (h : ∀ σ, expectN g σ K (fun bs => expect (ind (miss σ bs)) g σ) ≤ ε σ) :
    KnowledgeSoundAt g accepts R K ε :=
  ⟨fun _ seed => Extractor.rerunAll K seed answer, fun _ _ _ => Extractor.reruns_rerunAll _ _ _ _, fun σ _ =>
    (prRuns_mono (ev' := fun r => miss σ (List.ofFn fun i => play g σ (r.2 i)) (play g σ r.1)) fun r hr =>
      by_contra fun hm => hr.2 (by
        show ∃ w, Extractor.extract _ (Extractor.rerunAll K r.2 answer) = some w ∧ R w
        rw [Extractor.extract_rerunAll]
        exact hanswer σ r.2 _ hr.1 hm)).trans
      ((prRuns_out g σ K (miss σ)).trans_le (h σ))⟩

variable {W' : Type} {g : Game α} {accepts : α → Prop} {R : W → Prop} {R' : W' → Prop} {K : ℕ}
  {ε : Strategy g → ℝ}

/-- **Knowledge soundness for a second relation**, the extractor's answer read through `f`, which answers
in `R'` on every witness in `R`. -/
theorem KnowledgeSoundAt.filterMap (h : KnowledgeSoundAt g accepts R K ε) (f : W → Option W')
    (hf : ∀ w, R w → ∃ w', f w = some w' ∧ R' w') : KnowledgeSoundAt g accepts R' K ε :=
  KnowledgeSound.map (fun _ => f) (fun _ => hf)
    (fun extractor hK x seed oracle => by rw [Extractor.reruns_mapOutput]; exact hK x seed oracle)
    (fun _ _ _ _ himp hev => (prRuns_mono himp).trans hev) h

theorem KnowledgeSoundAt.map (h : KnowledgeSoundAt g accepts R K ε) (f : W → W') (hf : ∀ w, R w → R' (f w)) :
    KnowledgeSoundAt g accepts R' K ε :=
  h.filterMap (fun w => some (f w)) fun w hw => ⟨f w, rfl, hf w hw⟩

end Verity.Game
