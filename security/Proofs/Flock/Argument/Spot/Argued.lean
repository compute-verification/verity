import Proofs.Flock.Argument.Run.Sound
import Proofs.Flock.Argument.Statement.Executable
import Proofs.Core.Game.Trials
import security.Proofs.Protocols.SPOT.Sound
import evidence.Constructions.Flock.Reading
import evidence.Constructions.Flock.Binding

/-!
# Flock as a base argument: one selected statement, and its knowledge soundness at Core's run

A setting's setup fixes its statement, so each selected statement has a setting of its own, and the live coins
`Live s` are a type of that setting. The base argument's coins are one `Live` for every statement, drawn apart: each
selected statement's run reads its own.

* `Pr_le_of_update`: a bound over one statement's coins, whatever the others', is a bound over all of them.
* `Instance`: what one selected statement fixes, and what Flock's theorem asks of it.
* `Argued`: a statement as SPOT reads it, with Flock's knowledge error there (`KnowsAt`).
-/

set_option autoImplicit false

namespace Verity.Security

universe u

open Classical in
/-- A bound on an event's probability over one statement's coins and seed, whatever the others', bounds its
probability over all of them. -/
theorem Pr_le_of_update {Q : Type} [Fintype Q] {Co Sd : Q → Type} [∀ q, Fintype (Co q)] [∀ q, Nonempty (Co q)]
    [∀ q, Fintype (Sd q)] [∀ q, Nonempty (Sd q)] (q : Q)
    (event : ((q : Q) → Co q) × ((q : Q) → Sd q) → Prop) {κ : ℝ}
    (each : ∀ c₀ s₀, Claims.Pr (fun r : Co q × Sd q =>
      event (Function.update c₀ q r.1, Function.update s₀ q r.2)) ≤ κ) : Claims.Pr event ≤ κ := by
  let swap : (((q : Q) → Co q) × ((q : Q) → Sd q)) × (Co q × Sd q) →
      (((q : Q) → Co q) × ((q : Q) → Sd q)) × (Co q × Sd q) := fun z =>
    ((Function.update z.1.1 q z.2.1, Function.update z.1.2 q z.2.2), (z.1.1 q, z.1.2 q))
  have involutive : Function.Involutive swap := fun z => by simp [swap]
  have part : (0 : ℝ) < Fintype.card (Co q × Sd q) := by exact_mod_cast Fintype.card_pos
  have all : (0 : ℝ) < Fintype.card (((q : Q) → Co q) × ((q : Q) → Sd q)) := by exact_mod_cast Fintype.card_pos
  have double : ∑ ω : ((q : Q) → Co q) × ((q : Q) → Sd q), ∑ r : Co q × Sd q,
      (if event (swap (ω, r)).1 then (1 : ℝ) else 0) = ∑ ω : ((q : Q) → Co q) × ((q : Q) → Sd q),
        ∑ _r : Co q × Sd q, if event ω then (1 : ℝ) else 0 :=
    (Fintype.sum_prod_type fun z => if event (swap z).1 then (1 : ℝ) else 0).symm.trans
      ((Fintype.sum_equiv involutive.toPerm _ (fun z => if event z.1 then (1 : ℝ) else 0) fun _ => rfl).trans
        (Fintype.sum_prod_type _))
  have left : ∑ ω : ((q : Q) → Co q) × ((q : Q) → Sd q), ∑ r : Co q × Sd q,
      (if event (swap (ω, r)).1 then (1 : ℝ) else 0) ≤
      Fintype.card (((q : Q) → Co q) × ((q : Q) → Sd q)) * (κ * Fintype.card (Co q × Sd q)) := by
    rw [← nsmul_eq_mul, ← Finset.card_univ, ← Finset.sum_const]
    refine Finset.sum_le_sum fun ω _ => ?_
    have bound := each ω.1 ω.2
    simp only [Claims.Pr, Claims.prUniform, Finset.natCast_card_filter] at bound
    exact (div_le_iff₀ part).mp bound
  rw [double] at left
  simp only [Finset.sum_const, Finset.card_univ, nsmul_eq_mul] at left
  simp only [Claims.Pr, Claims.prUniform, Finset.natCast_card_filter]
  rw [div_le_iff₀ all]
  rw [← Finset.mul_sum] at left
  nlinarith [left, part]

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
  obtain ⟨E, exact, sound⟩ := KnowledgeSound.family (Pv := fun _ => Pv) R run acc Kr
    (fun q P event => Claims.Pr event ≤ κ q P) h
  exact ⟨E, exact, fun P q => Pr_le_of_update q _ (sound (fun _ => P) q)⟩

end Verity.Security

namespace FlockArgument

open Verity Verity.Flock.Argument Verity.Security Verity.Security.Sampled FlockSoundness FlockSoundness.Model
open Rounds (Message History)
open FlockSoundness.Refine (H512 enc512 leaf512 Dig)

universe v

/-- **What one selected statement fixes**, and what knowledge soundness at Core's run asks of it: its setting
and the verifier's first message, the setting's scope, the executable's table and ports with their place in
the setting's statement, that the rows open, and that Core's runs are plays of the table's game.

`instance_of_setting` (`Headline.lean`) proves `scope`, `placed`, `opens` with its `salt`, and `simulates`
for a setting `Session.setting` builds; `Child.instance` (`Composed.lean`) is the instance it gives. -/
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

open FlockSoundness.Accounting FlockSoundness.Discharge.Exec Verity.Game in
/-- The plain table game's knowledge error is no negative number. -/
theorem PlainTable.knowledgeError_nonneg {F K : Type} [Field F] [Fintype F] [DecidableEq F] [Field K] [Fintype K]
    [DecidableEq K] {D Sl : Type} [Inhabited D] [Inhabited Sl] {A : Arith F K} (H : List UInt8 → D)
    (E : Merkle.Enc (List F) D) (Lf : Merkle.Leaf (List F) Sl D H) (I : PlainTable A) (σ : Strategy (I.game H E Lf))
    (reruns : ℕ) : 0 ≤ I.knowledgeError H E Lf σ reruns := by
  have h0 : 0 ≤ adv₀L A H E Lf I.S I.sch I.hm I.ptLocal I.mPts σ := by
    unfold adv₀L expect₂
    exact expect_nonneg (fun _ => expect_nonneg (fun _ => ind_nonneg _ _) _ _) _ _
  unfold PlainTable.knowledgeError
  have := I.epsMinus_nonneg H E Lf σ
  positivity

/-- **Knowledge soundness of one statement at Core's run of a profile `o`**, with the error `error` at a number of
reruns and a prover: for every relation `R` a map `f` carries the table statement's holding witnesses into, over the
live coins and a seed of `reruns ≥ 1` of them, the run accepts while the extractor returns no witness in `R` with
probability at most `error reruns prover`. -/
def KnowsAt (o : Verity.Flock.Argument.Ops) (s : Setting) (first : Message) (tb : Table)
    (l : Ports tb.circuit.Gate 1024) (error : ℕ → Rounds.Reply Ask → ℝ) : Prop :=
  ∀ {W : Type} (R : W → Prop) (f : (tb.statement l).Witness → W),
    (∀ w, (tb.statement l).Holds Op.eval w → R (f w)) → ∀ reruns, 1 ≤ reruns →
      KnowledgeSound (Statement := Unit) (Prover := Rounds.Reply Ask) (Seed := Fin reruns → Live s)
        (fun _ wit => R wit) id (fun prover ω _ => runAtWith o s first prover ω) (fun _ run => Accepted s run)
        (fun Ex => ∀ x seed oracle, (Ex x seed).reruns oracle = reruns)
        (fun prover _ ev => Claims.Pr ev ≤ error reruns prover)

/-- **One selected statement at a profile, as two-stage SPOT reads it**: the profile, its setting and the verifier's
first message, the executable's table and ports, and Flock's knowledge error there (`bound`) with its knowledge soundness at
Core's run. `Instance.argued` is the plain one; `Masked.Child.argued` the masked one. -/
structure Argued where
  ops : Verity.Flock.Argument.Ops
  setting : Setting
  first : Message
  table : Table
  ports : Ports table.circuit.Gate 1024
  bound : ℕ → Rounds.Reply Ask → ℝ
  nonneg : ∀ reruns prover, 0 ≤ bound reruns prover
  sound : KnowsAt ops setting first table ports bound

/-- **The plain instance as two-stage SPOT reads it**: Core's run of `Plain.ops`, the table game's knowledge error at
the strategy the simulation gives (`session_knowledge_sound`). -/
noncomputable def Instance.argued (I : Instance) : Argued where
  ops := Verity.Flock.Plain.ops
  setting := I.setting
  first := I.first
  table := I.table
  ports := I.ports
  bound reruns prover := I.scope.table.knowledgeError H512 enc512 leaf512 (I.simulates.strategy prover) reruns
  nonneg _ _ := PlainTable.knowledgeError_nonneg _ _ _ _ _ _
  sound R f hf reruns positive := by
    rw [← runAt_eq]
    exact session_knowledge_sound I.scope I.first R (fun z => f (I.placed.witness I.ports I.salt z))
      (fun _ sat => hf _ (I.placed.holds I.ports I.salt I.opens sat)) I.simulates reruns positive

namespace Argued

variable {Q S : Type} (F : Q → Argued)

/-- A witness of one of the statements, with the statement it is for. -/
abbrev Witness : Type := (q : Q) × ((F q).table.statement (F q).ports).Witness

/-- The base relation: a witness for this statement, which holds. -/
def Related (q : Q) (a : Witness F) : Prop := ∃ w, a = ⟨q, w⟩ ∧ ((F q).table.statement (F q).ports).Holds Op.eval w

/-- The live coins of every statement, drawn apart. -/
abbrev Coins : Type := (q : Q) → Live (F q).setting

/-- The extractor's seed for every statement. -/
abbrev Seed (reruns : ℕ) : Type := (q : Q) → Fin reruns → Live (F q).setting

/-- Core's run of a prover on a statement, at that statement's coins, under its profile. -/
def run (prover : Rounds.Reply Ask) (ω : Coins F) (q : Q) : Except String History :=
  runAtWith (F q).ops (F q).setting (F q).first prover (ω q)

/-- Flock's knowledge error at a statement and a prover. -/
noncomputable def error (reruns : ℕ) (q : Q) (prover : Rounds.Reply Ask) : ℝ := (F q).bound reruns prover

theorem error_nonneg (reruns : ℕ) (q : Q) (prover : Rounds.Reply Ask) : 0 ≤ error F reruns q prover :=
  (F q).nonneg reruns prover

open Classical in
/-- **Flock at Core's run is knowledge sound over the selected statements.** A statement is proved by the
instance at its `key`, on that instance's own coins. -/
theorem knowledge_sound [Fintype Q] (key : S → Q) (reruns : ℕ) (positive : 1 ≤ reruns) :
    KnowledgeSound (Seed := Seed F reruns) (fun st => Related F (key st)) id
      (fun prover ω st => run F prover ω (key st)) (fun st out => Accepted (F (key st)).setting out)
      (fun Ex => ∀ st seed oracle, (Ex st seed).reruns oracle = reruns)
      (fun prover st event => Claims.Pr event ≤ error F reruns (key st) prover) := by
  obtain ⟨E, exact, sound⟩ := KnowledgeSound.apart (Related F)
    (fun q prover ω => runAtWith (F q).ops (F q).setting (F q).first prover ω)
    (fun q out => Accepted (F q).setting out) reruns (error F reruns) fun q =>
    (F q).sound (fun a => Related F q a) (fun w => ⟨q, w⟩) (fun _ hw => ⟨_, rfl, hw⟩) reruns positive
  exact ⟨fun st => E (key st), fun st => exact (key st), fun prover st => sound prover (key st)⟩

end Argued

end FlockArgument
