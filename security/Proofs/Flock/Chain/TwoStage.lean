import Proofs.Flock.Chain.RefineSound
import Proofs.Core.Game.Trials
import security.Proofs.Protocols.SPOT.Sound

/-!
# Two-stage SPOT over Flock at Core's run

`Verity.Security.Sampled.two_stage_sound` takes any knowledge-sound base argument. This module gives it Flock
at Core's run (`session_knowledge_sound`) as the base.

A setting's setup fixes its statement, so each selected statement has a setting of its own, and the live coins
`Live s` are a type of that setting. The base argument's coins are therefore one `Live` for every statement,
drawn apart: each selected statement's run reads its own.

* `KnowledgeSound.apart`: one extractor for finitely many statements whose coins are drawn apart, each
  statement's bound read over all of them.
* `Instance`: what one selected statement fixes, and what Flock's theorem asks of it.
* `two_stage_sound`: the bound of SPOT's theorem with `⌊ε_know · |Ω|⌋` charged to each selected child.

This module is a root of its own, outside `Proofs.Flock.Chain`: the deployed tree's `Verity.SamplingDesign`
(`Definitions.Core.Draw`) and Core's (`verity.protocols.proof.Sampling`) share a name, so a module importing Core's
SPOT cannot import the chain's modules that reach the deployed one (`Collisions`, `Complete`, `PlacedSetup`).
-/

set_option autoImplicit false

namespace Verity.Security

universe u

open Classical in
/-- Each coordinate of two uniform dependent families, read together, is uniform. -/
theorem Pr_eval_pair {Q : Type} [Fintype Q] {Co Sd : Q → Type} [∀ q, Fintype (Co q)] [∀ q, Nonempty (Co q)]
    [∀ q, Fintype (Sd q)] [∀ q, Nonempty (Sd q)] (q : Q) (event : Co q × Sd q → Prop) :
    Claims.Pr (fun r : ((q : Q) → Co q) × ((q : Q) → Sd q) => event (r.1 q, r.2 q)) = Claims.Pr event := by
  let pairs : ((q : Q) → Co q) × ((q : Q) → Sd q) ≃ ((q : Q) → Co q × Sd q) :=
    ⟨fun r q => (r.1 q, r.2 q), fun f => (fun q => (f q).1, fun q => (f q).2), fun _ => rfl, fun _ => rfl⟩
  let split := pairs.trans (Equiv.piSplitAt q fun q => Co q × Sd q)
  have fibre : ∀ r, event (r.1 q, r.2 q) ↔ event (split r).1 := fun _ => Iff.rfl
  simp only [Claims.Pr, Claims.prUniform]
  rw [Finset.card_bij (fun r _ => split r) (t := Finset.univ.filter fun z => event z.1)
    (fun r h => Finset.mem_filter.mpr ⟨Finset.mem_univ _, (fibre r).mp (Finset.mem_filter.mp h).2⟩)
    (fun _ _ _ _ h => split.injective h)
    (fun z h => ⟨split.symm z, Finset.mem_filter.mpr ⟨Finset.mem_univ _, (fibre _).mpr (by
      rw [split.apply_symm_apply]; exact (Finset.mem_filter.mp h).2)⟩, split.apply_symm_apply z⟩)]
  rw [Fintype.card_congr split, Fintype.card_prod]
  have filtered : (Finset.univ.filter fun z : (Co q × Sd q) × ((j : {j // j ≠ q}) → Co j × Sd j) => event z.1) =
      (Finset.univ.filter event) ×ˢ Finset.univ := by
    ext z; simp
  rw [filtered, Finset.card_product, Finset.card_univ]
  have rest : (Fintype.card ((j : {j // j ≠ q}) → Co j × Sd j) : ℝ) ≠ 0 := by
    exact_mod_cast Fintype.card_ne_zero
  push_cast
  rw [mul_div_mul_right _ _ rest]

open Classical in
/-- **One extractor for finitely many statements whose coins are drawn apart.** The coins and the seed hold a
part for each statement, and a run at `q` reads the part at `q`. If every statement has an extractor of
exactly `Kr` reruns with a bound `κ q` on the uniform probability over its own coins and seed, one extractor
serves them all, with `κ q` a bound over the coins and seeds of every statement. -/
theorem KnowledgeSound.apart {Q W T : Type} {Pv : Type u} [Fintype Q] {Co Sd : Q → Type}
    [∀ q, Fintype (Co q)] [∀ q, Nonempty (Co q)] [∀ q, Fintype (Sd q)] [∀ q, Nonempty (Sd q)]
    (R : Q → W → Prop) (run : (q : Q) → Pv → Co q → T) (acc : Q → T → Prop) (Kr : ℕ) (κ : Q → Pv → ℝ)
    (h : ∀ q, KnowledgeSound (Statement := Unit) (Seed := Sd q) (fun _ w => R q w) id
      (fun P c _ => run q P c) (fun _ t => acc q t)
      (fun Ex => ∀ u seed oracle, (Ex u seed).reruns oracle = Kr) (fun P _ event => Claims.Pr event ≤ κ q P)) :
    KnowledgeSound (Statement := Q) (Seed := (q : Q) → Sd q) R id
      (fun P (c : (q : Q) → Co q) q => run q P (c q)) acc
      (fun Ex => ∀ q seed oracle, (Ex q seed).reruns oracle = Kr)
      (fun P q event => Claims.Pr event ≤ κ q P) := by
  let lift : (q : Q) → Co q → (q' : Q) → Co q' := fun q c =>
    Function.update (fun q' => Classical.arbitrary (Co q')) q c
  refine ⟨fun q seed => ((Classical.choose (h q)) () (seed q)).mapCoins (lift q), fun q seed oracle => ?_,
    fun P q => ?_⟩
  · rw [Extractor.reruns_mapCoins]
    exact (Classical.choose_spec (h q)).1 () (seed q) _
  · have bound := (Classical.choose_spec (h q)).2 P ()
    simp only [Sound, id, Function.update_self, Extractor.extract_mapCoins, lift] at bound ⊢
    rw [← Pr_eval_pair q] at bound
    exact bound

end Verity.Security

namespace FlockChain

open Verity Verity.Flock.Argument Verity.Security Verity.Security.Sampled FlockSoundness FlockSoundness.Model
open Rounds (Message History)
open FlockSoundness.Refine (H512 enc512 leaf512 Dig)

local instance : Inhabited Dig := ⟨H512 []⟩

universe v

/-- **What one selected statement fixes**, and what knowledge soundness at Core's run asks of it: its setting
and the verifier's first message, the setting's scope, the executable's table and ports with their place in
the setting's statement, that the rows open, and that Core's runs are plays of the table's game. -/
structure Instance where
  setting : Setting
  first : Message
  {stmt : _root_.Flock.Stmt}
  {schedule : _root_.Flock.Schedule}
  {m k0 : ℕ}
  {l₀ l₁ : Accounting.Level}
  {rest : List Accounting.Level}
  {ext : ℕ}
  scope : Scope setting stmt schedule m k0 l₀ l₁ rest ext
  table : Table
  placed : Placed table scope.table.S
  ports : Ports table.circuit.Gate 1024
  salt : Fin ports.length → Fin 1536 → Fin (2 ^ scope.table.S.m)
  opens : RowsOpen placed ports salt
  simulates : Simulates (runAt setting first) (Accepted setting) (scope.table.game H512 enc512 leaf512)
    (·.accepted = true) (scope.table.openings H512 enc512 leaf512)

namespace Instance

variable {Q : Type} (F : Q → Instance)

/-- A witness of one of the statements, with the statement it is for. -/
abbrev Witness : Type := (q : Q) × ((F q).table.statement (F q).ports).Witness

/-- The base relation: a witness for this statement, which holds. -/
def Related (q : Q) (a : Witness F) : Prop := ∃ w, a = ⟨q, w⟩ ∧ ((F q).table.statement (F q).ports).Holds Op.eval w

/-- The live coins of every statement, drawn apart. -/
abbrev Coins : Type := (q : Q) → Live (F q).setting

/-- The extractor's seed for every statement. -/
abbrev Seed (reruns : ℕ) : Type := (q : Q) → Fin reruns → Live (F q).setting

/-- Core's run of a prover on a statement, at that statement's coins. -/
def run (prover : Rounds.Reply Ask) (ω : Coins F) (q : Q) : Except String History :=
  runAt (F q).setting (F q).first prover (ω q)

/-- Flock's knowledge error at a statement and a prover. -/
noncomputable def error (reruns : ℕ) (q : Q) (prover : Rounds.Reply Ask) : ℝ :=
  (F q).scope.table.knowledgeError H512 enc512 leaf512 ((F q).simulates.strategy prover) reruns

open Classical in
/-- **Flock at Core's run is knowledge sound over the selected statements**, each on coins of its own. -/
theorem knowledge_sound [Fintype Q] (reruns : ℕ) (positive : 1 ≤ reruns) :
    KnowledgeSound (Seed := Seed F reruns) (Related F) id (run F) (fun q out => Accepted (F q).setting out)
      (fun Ex => ∀ q seed oracle, (Ex q seed).reruns oracle = reruns)
      (fun prover q event => Claims.Pr event ≤ error F reruns q prover) :=
  KnowledgeSound.apart (Related F) (fun q prover ω => runAt (F q).setting (F q).first prover ω)
    (fun q out => Accepted (F q).setting out) reruns (error F reruns) fun q =>
    session_knowledge_sound (F q).scope (F q).first (fun a => Related F q a)
      (fun z => ⟨q, (F q).placed.witness (F q).ports (F q).salt z⟩)
      (fun _ satisfied => ⟨_, rfl, (F q).placed.holds (F q).ports (F q).salt (F q).opens satisfied⟩)
      (F q).simulates reruns positive

end Instance

variable {A R B X C₁ C₂ Blind : Type} {Op' : ℕ → Type} {width : ℕ}

open Classical in
/-- **Two-stage SPOT over Flock at Core's run.** The selected statements are a finite type `Q`, each with
what `Instance` holds; a SPOT prover runs one reply function of Core's rounds for each selected child. The
experiment is uniform: both samples, and for every statement its live coins and the extractor's `reruns`
coin vectors, each point once. Then `Extracted.Bounded` holds of what Flock's extractor returns, and what is
charged to the argument is, for each pair of samples and selected child, `⌊ε_know · |Ω|⌋` at the child's
statement and prover, `Ω` the coins and seeds. `read` says how a statement of a Flock table is a statement
about one child of the circuit `D`. -/
theorem two_stage_sound {s : SamplingDesign A R B} {harmful : (B → Bool) → Prop} {δ : ErrorRate}
    (coverage : Coverage s harmful δ) {Q : Type} [Fintype Q] (F : Q → Instance) (reruns : ℕ)
    (positive : 1 ≤ reruns) {D : CircuitDescription Op'} {eval : ∀ {n}, Op' n → Bits n → Bool}
    {commit : Commitment Blind width} (d : Design X C₁ A C₂ R s.Child Q) (x : X)
    (needs : ∀ a r, d.selected x a r = s.selected (a, r)) (p : Prover C₁ A C₂ R s.Child (Rounds.Reply Ask))
    (read : Reading s D commit eval (Instance.Related F) fun w j =>
      d.statement x p.first w.1 (p.second w.1) w.2 j)
    {parent : B → D.Gate → Prop} (ρ : Refinement s D parent read.child read.ports)
    (tables : Tables s D parent read.ports) :
    ∃ E : Q → Instance.Seed F reruns → Extractor (Instance.Coins F) (Except String History) (Instance.Witness F),
      (∀ q seed oracle, (E q seed).reruns oracle = reruns) ∧
      let y := read.extracted E fun w j ω =>
        Instance.run F (p.base w.1 w.2 j) ω (d.statement x p.first w.1 (p.second w.1) w.2 j)
      let accepted := fun u : (A × R) × (Instance.Coins F × Instance.Seed F reruns) =>
        Sampled.accepts d (fun q out => Accepted (F q).setting out) x
          (Sampled.run d (Instance.run F) p (verifier id (u.1.1, u.1.2, u.2.1)) x)
      y.Bounded parent harmful δ (trials id) tables.one tables.two accepted
        (s.pairs.map fun w => ((s.selected w).map fun j =>
          ⌊Instance.error F reruns (d.statement x p.first w.1 (p.second w.1) w.2 j) (p.base w.1 w.2 j) *
            Fintype.card (Instance.Coins F × Instance.Seed F reruns)⌋₊).sum).sum :=
  Sampled.two_stage_sound coverage (Instance.knowledge_sound F reruns positive) d x needs p
    (fun _ _ _ _ event bound => hits_le_of_mean id event (by
      simpa only [Claims.Pr, Claims.prUniform, Finset.natCast_card_filter, id] using bound))
    read ρ tables

end FlockChain
