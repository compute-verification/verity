import Proofs.Flock.Chain.Coins
import security.Definitions.Argument

/-!
# Knowledge soundness for a named extractor, for any game

* `rerunAll K seed answer`: the extractor that reruns the prover on each of `K` coins of its seed and returns `answer`
  of the transcripts, in exactly `K` reruns.
* `RerunSound g accepts R answer runs B`: **the conclusion of a knowledge theorem, for a named extractor**. For every
  prover `σ` of `g`, over a uniform fresh tape and `runs` uniform independent tapes, the fresh run is accepted while
  `answer` of the `runs` outputs is no witness in `R` with probability at most `B σ`.
* `RerunSound.knowledgeSound`: it is `Verity.Security.KnowledgeSound` for the extractor `rerunAll runs seed answer`,
  under any requirement that extractor meets.
  `RerunSound.map`: a witness map carries it from one relation to another.
* `rerunSound_of_joint`: it follows, for a game that starts with a message, from the joint bound over the reruns of
  the game after that message.
-/

set_option autoImplicit false

namespace FlockChain

open Verity Verity.Game

/-! ## Rerunning on chosen coins -/

/-- Rerun on each of `K` coins in order, then answer from the transcripts in that order. -/
def rerunAll {Co T W : Type} : (K : ℕ) → (Fin K → Co) → (List T → Option W) → Security.Extractor Co T W
  | 0, _, f => .output (f [])
  | K + 1, cs, f => .rerun (cs 0) fun t => rerunAll K (fun i => cs i.succ) fun ts => f (t :: ts)

theorem extract_rerunAll {Co T W : Type} (oracle : Co → T) : ∀ (K : ℕ) (cs : Fin K → Co) (f : List T → Option W),
    (rerunAll K cs f).extract oracle = f (List.ofFn fun i => oracle (cs i))
  | 0, _, _ => rfl
  | K + 1, cs, f => by
      simp only [rerunAll, Security.Extractor.extract, List.ofFn_succ]
      exact extract_rerunAll oracle K _ _

theorem reruns_rerunAll {Co T W : Type} (oracle : Co → T) : ∀ (K : ℕ) (cs : Fin K → Co) (f : List T → Option W),
    (rerunAll K cs f).reruns oracle = K
  | 0, _, _ => rfl
  | K + 1, cs, f => by
      simp only [rerunAll, Security.Extractor.reruns]
      rw [reruns_rerunAll oracle K]

/-! ## The named extractor's bound -/

variable {β W W' : Type}

open Classical in
/-- **A named extractor is knowledge sound**: rerun the prover `runs` times, answer `answer` of the outputs. Over a
uniform fresh tape and `runs` uniform independent tapes, the fresh run is accepted while the answer is no witness in
`R` with probability at most `B σ`. -/
def RerunSound (g : Game β) (accepts : β → Prop) (R : W → Prop) (answer : List β → Option W) (runs : ℕ)
    (B : Strategy g → ℝ) : Prop :=
  ∀ σ : Strategy g, mean (fun r : Tape g σ × (Fin runs → Tape g σ) =>
    ind (fun p : β × List β => accepts p.1 ∧ ¬ ∃ w, answer p.2 = some w ∧ R w)
      (Tape.out g σ r.1, List.ofFn fun i => Tape.out g σ (r.2 i))) ≤ B σ

/-- **A witness map carries `RerunSound` to another relation**: answer through `φ`. -/
theorem RerunSound.map {g : Game β} {accepts : β → Prop} {R : W → Prop} {answer : List β → Option W} {runs : ℕ}
    {B : Strategy g → ℝ} (h : RerunSound g accepts R answer runs B) {R' : W' → Prop} (φ : W → Option W')
    (hφ : ∀ w, R w → ∃ w', φ w = some w' ∧ R' w') :
    RerunSound g accepts R' (fun bs => (answer bs).bind φ) runs B := by
  classical
  intro σ
  refine (mean_le fun r => ind_le_ind fun ⟨hacc, hnot⟩ => ⟨hacc, ?_⟩).trans (h σ)
  rintro ⟨w, hw, hR⟩
  obtain ⟨w', hw', hR'⟩ := hφ w hR
  refine hnot ⟨w', ?_, hR'⟩
  show (answer _).bind φ = some w'
  rw [hw]
  exact hw'

open Classical in
/-- **`RerunSound` is `Verity.Security.KnowledgeSound`** for the extractor that reruns on its seed's `runs` coins and
answers `answer`, under any requirement `good` that extractor meets: that it is that extractor (`rfl`), or that it
makes exactly `runs` reruns (`reruns_rerunAll`). -/
theorem RerunSound.knowledgeSound {g : Game β} {accepts : β → Prop} {R : W → Prop} {answer : List β → Option W}
    {runs : ℕ} {B : Strategy g → ℝ} (h : RerunSound g accepts R answer runs B)
    (good : (Unit → (Fin runs → Coins g) → Security.Extractor (Coins g) β W) → Prop)
    (hgood : good fun _ seed => rerunAll runs seed answer) :
    Security.KnowledgeSound (Statement := Unit) (Prover := Strategy g) (Seed := Fin runs → Coins g)
      (fun _ w => R w) id (fun σ c _ => play g σ c) (fun _ o => accepts o) good
      (fun σ _ ev => mean (fun r : Tape g σ × (Fin runs → Tape g σ) =>
          ind ev (embed _ σ r.1, fun i => embed _ σ (r.2 i))) ≤ B σ) := by
  refine ⟨fun _ seed => rerunAll runs seed answer, hgood, fun σ x => ?_⟩
  refine (mean_le fun r => ind_le_ind fun ⟨hacc, hnot⟩ => ?_).trans (h σ)
  simp only [id, play_embed] at hacc hnot
  refine ⟨hacc, fun hw => hnot ?_⟩
  rw [extract_rerunAll]
  simp only [play_embed]
  exact hw

open Classical in
/-- **`RerunSound` from the joint bound of a game's reruns.** For a game that starts with a message `m` and continues
as `k m`: if, over `runs` independent runs of `k m` and a fresh one, the fresh run has `Acc` while the runs fail
`Good m` with probability at most `B σ` (`hjoint`), and `answer` turns every `Good` list of runs into a witness in `R`
(`hans`), then `answer` is `RerunSound` within `B`. -/
theorem rerunSound_of_joint {M : Type} (k : M → Game β) (Acc : β → Prop) (R : W → Prop)
    (Good : M → List β → Prop) (answer : List β → Option W) (runs : ℕ) (B : Strategy (Game.send M k) → ℝ)
    (hans : ∀ (σ : Strategy (Game.send M k)) (ts : Fin runs → Tape (k σ.1) σ.2),
      Good σ.1 (List.ofFn fun i => Tape.out (k σ.1) σ.2 (ts i)) →
        ∃ w, answer (List.ofFn fun i => Tape.out (k σ.1) σ.2 (ts i)) = some w ∧ R w)
    (hjoint : ∀ σ : Strategy (Game.send M k),
      expectN (k σ.1) σ.2 runs (fun bs => expect (ind fun o => Acc o ∧ ¬ Good σ.1 bs) (k σ.1) σ.2) ≤ B σ) :
    RerunSound (Game.send M k) Acc R answer runs B := by
  intro σ
  have hpt : ∀ r : Tape (Game.send M k) σ × (Fin runs → Tape (Game.send M k) σ),
      ind (fun p : β × List β => Acc p.1 ∧ ¬ ∃ w, answer p.2 = some w ∧ R w)
        (Tape.out (Game.send M k) σ r.1, List.ofFn fun i => Tape.out (Game.send M k) σ (r.2 i)) ≤
      ind (fun o : β => Acc o ∧ ¬ Good σ.1 (List.ofFn fun i => Tape.out (Game.send M k) σ (r.2 i)))
        (Tape.out (Game.send M k) σ r.1) :=
    fun r => ind_le_ind fun ⟨hacc, hnot⟩ => ⟨hacc, fun hgood => hnot (hans σ r.2 hgood)⟩
  refine (mean_le hpt).trans ?_
  have e1 := expectN_eq_mean (k σ.1) σ.2 runs fun bs => expect (ind fun o => Acc o ∧ ¬ Good σ.1 bs) (k σ.1) σ.2
  refine le_of_eq_of_le (Eq.trans ?_ e1.symm) (hjoint σ)
  rw [mean_prod_right]
  refine mean_congr fun ts => ?_
  rw [expect_eq_mean]
  rfl

end FlockChain
