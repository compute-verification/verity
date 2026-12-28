import Proofs.Flock.Argument.Run.Sound
import Proofs.Flock.Argument.Statement.Executable
import Proofs.Core.Game.Trials
import security.Proofs.Protocols.SPOT.Sound
import evidence.Constructions.Flock.Reading
import evidence.Constructions.Flock.Binding

/-!
# Two-stage SPOT over Flock at Core's run

`Verity.Security.Sampled.two_stage_sound` takes any knowledge-sound base argument. This module gives it Flock
at Core's run (`session_knowledge_sound`) as the base.

A setting's setup fixes its statement, so each selected statement has a setting of its own, and the live coins
`Live s` are a type of that setting. The base argument's coins are therefore one `Live` for every statement,
drawn apart: each selected statement's run reads its own.

* `KnowledgeSound.apart`: `KnowledgeSound.family` for finitely many statements and one type of prover, each
  statement's bound averaged over the coins of the others, so it is a probability over all of them.
* `Instance`: what one selected statement fixes, and what Flock's theorem asks of it.
* `two_stage_sound`: the bound of SPOT's theorem with `⌊ε_know · |Ω|⌋` charged to each selected child.
* `Selects`: that the instances are Flock's tables for the selected children of a chain's layout.
* `two_stage_chain`: `two_stage_sound` at the checked layout of a chain of sixteen pairs, and
  `two_stage_table` at a table whose layout the verifier accepts.

This module takes the instances and `Selects` as hypotheses and does not import `Headline.lean`. `Composed.lean`
joins the two: `instance_of_setting` fills `Instance`, `Premises.selects` fills `Selects` (`selects_registered`),
and `two_stage_registered` is `two_stage_table` with neither as a hypothesis.

Core's sampling design is `Verity.SPOT.SamplingDesign`, given here by a `Verity.SPOT.Table`; the deployed tree's `Verity.SamplingDesign`
(`Definitions.Core.Draw`) is another definition, and this package's environment holds both.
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

variable {A R B X C₁ C₂ Blind S : Type} {Op' : ℕ → Type} {width : ℕ}

open Classical in
/-- **Two-stage SPOT over Flock at Core's run.** Finitely many instances `F` prove the selected statements,
the statement `st` by the instance at `key st`; a SPOT prover runs one reply function of Core's rounds for each selected child. The
experiment is uniform: both samples, and for every instance its live coins and the extractor's `reruns`
coin vectors, each point once. Then `Extracted.Bounded` holds of what Flock's extractor returns, and what is
charged to the argument is, for each pair of samples and selected child, `⌊ε_know · |Ω|⌋` at the child's
statement and prover, `Ω` the coins and seeds. `read` says how a statement of a Flock table is a statement
about one child of the circuit `D`. -/
theorem two_stage_sound {s : SPOT.Table A R B} {harmful : (B → Bool) → Prop} {δ : ErrorRate}
    (coverage : Coverage s.design s.first s.second harmful δ) {Q : Type} [Fintype Q] (F : Q → Argued) (reruns : ℕ)
    (positive : 1 ≤ reruns) (key : S → Q) {D : CircuitDescription Op'} {assign : D.Gate → Option s.Child}
    {eval : ∀ {n}, Op' n → Bits n → Bool}
    {commit : Commitment Blind width} (d : Design X C₁ A C₂ R s.Child S) (x : X)
    (needs : ∀ a r, d.selected x a r = s.selected (a, r)) (p : Prover C₁ A C₂ R s.Child (Rounds.Reply Ask))
    (read : Reading s D assign commit eval (fun st => Argued.Related F (key st)) fun w j =>
      d.statement x p.first w.1 (p.second w.1) w.2 j)
    (ported : Ported s D assign read.ports) (tables : Tables s D assign read.ports) :
    ∃ E : S → Argued.Seed F reruns → Extractor (Argued.Coins F) (Except String History) (Argued.Witness F),
      (∀ st seed oracle, (E st seed).reruns oracle = reruns) ∧
      let y := read.extracted E fun w j ω =>
        Argued.run F (p.base w.1 w.2 j) ω (key (d.statement x p.first w.1 (p.second w.1) w.2 j))
      let accepted := fun u : (A × R) × (Argued.Coins F × Argued.Seed F reruns) =>
        Sampled.accepts d (fun st out => Accepted (F (key st)).setting out) x
          (Sampled.run d (fun prover ω st => Argued.run F prover ω (key st)) p (verifier id (u.1.1, u.1.2, u.2.1)) x)
      y.Bounded harmful δ (trials id) tables.one tables.two accepted
        (s.pairs.map fun w => ((s.selected w).map fun j =>
          ⌊Argued.error F reruns (key (d.statement x p.first w.1 (p.second w.1) w.2 j)) (p.base w.1 w.2 j) *
            Fintype.card (Argued.Coins F × Argued.Seed F reruns)⌋₊).sum).sum :=
  Sampled.two_stage_sound coverage (Argued.knowledge_sound F key reruns positive) d x needs p
    (fun _ _ _ _ event bound => hits_le_of_pr id event bound)
    read ported tables

/-! ## At a chain's layout -/

section Layout

variable {c : Chain} {blocks : ℕ} {r₁ : List ℕ}

/-- A trace of a table's circuit as a trace of `n` independent instances of the chain's wiring: the same
gates, where the two circuits are one. -/
def retrace {n : ℕ} {tb : Table} (τ : tb.circuit.Trace) : (c.wiring.circuit n).Trace := fun g =>
  if lt : g.val < tb.circuit.size then τ ⟨g.val, lt⟩ else false

variable (c blocks r₁) in
/-- The layout of a chain of `blocks` pairs whose instances commit their first port, the row `r₁` and
their output. -/
abbrev layout : PortLayout (c.circuit (2 * blocks)) :=
  c.layout [(List.range c.first).map (· + 1), r₁, c.out.toList] blocks

/-- **A table of one instance read as a child of the chain**: `Chain.child_holds` at a table whose wiring
and population are the chain's, which claims the child's instance alone and lists its three rows under the
commitments selected for the child. -/
theorem child_of_table (wf : c.wellFormed = true) (small : ∀ p ∈ r₁, p < c.wiring.stride) (i : Fin blocks)
    (k : Fin 2) (one : Fin blocks → ℕ → Bits 1024) (two : ℕ → Bits 1024) (tb : Table)
    (l : Ports tb.circuit.Gate 1024) (wiring : tb.wiring = c.wiring) (population : tb.population = 2 * blocks)
    (ids : tb.ids = [2 * i.val + k.val])
    (plain : l.map (fun e => (e.1.gates.map Fin.val, e.2)) =
      (c.table r₁ i k one two).map fun e => (e.1.map (c.wiring.place (2 * i.val + k.val)), e.2))
    (a : (tb.statement l).Witness) (sound : (tb.statement l).Holds Op.eval a) :
    ((layout c blocks r₁).statement rowCommitment one two i k).Holds Op.eval
      ⟨c.lift (retrace a.trace) (2 * i.val + k.val),
        fun q => if lt : q.val < l.length then a.blind ⟨q.val, lt⟩ else fun _ => false⟩ := by
  obtain ⟨wiring', rows, population', ids', commitments⟩ := tb
  simp only at wiring population ids
  subst wiring population ids
  obtain ⟨length, holds⟩ := Chain.child_holds wf small i k one two (Table.statement _ l) (fun g at_ => by
    show [2 * i.val + k.val].contains (g.val / c.wiring.stride) = true
    rw [at_]
    simp) plain a sound
  have same : (retrace a.trace : (c.wiring.circuit (2 * blocks)).Trace) = a.trace := by
    funext g
    simp only [retrace, g.isLt, dite_true]
  have blinds : (fun q : Fin ((layout c blocks r₁).statement rowCommitment one two i k).ports.length =>
      if lt : q.val < l.length then a.blind ⟨q.val, lt⟩ else fun _ => false) = fun q => a.blind (q.cast length) := by
    funext q
    have lt : q.val < l.length := length ▸ q.isLt
    simp only [lt, dite_true]
    rfl
  rw [same, blinds]
  exact holds

/-- **A table's ports are its three rows placed, under its three digests**: `Table.ports_placed` read
against rows and digests given as one list. -/
theorem plain_of_table {h : ℕ} {tb : Table} {l : Ports tb.circuit.Gate 1024} (wiring : tb.wiring = c.wiring)
    (ids : tb.ids = [h]) (ports : tb.ports = .ok l) {r₀ r₂ : List ℕ}
    (rows : tb.rows.map (·.gates) = [r₀, r₁, r₂]) {T : List (List ℕ × Bits 1024)}
    (gates : T.map (·.1) = [r₀, r₁, r₂])
    (digests : [rowBits 1024 (tb.commitments.getD 0 .empty), rowBits 1024 (tb.commitments.getD 1 .empty),
      rowBits 1024 (tb.commitments.getD 2 .empty)] = T.map (·.2)) :
    l.map (fun e => (e.1.gates.map Fin.val, e.2)) = T.map fun e => (e.1.map (c.wiring.place h), e.2) := by
  rw [Table.ports_placed ids (by simpa using congrArg List.length rows) ports, wiring]
  generalize tb.rows = R at rows
  rcases R with _ | ⟨x₀, _ | ⟨x₁, _ | ⟨x₂, _ | ⟨x₃, R⟩⟩⟩⟩ <;> simp at rows
  rcases T with _ | ⟨t₀, _ | ⟨t₁, _ | ⟨t₂, _ | ⟨t₃, T⟩⟩⟩⟩ <;> simp at gates digests
  obtain ⟨g₀, g₁, g₂⟩ := rows
  obtain ⟨e₀, e₁, e₂⟩ := gates
  obtain ⟨d₀, d₁, d₂⟩ := digests
  simp [List.zipIdx, g₀, g₁, g₂, e₀, e₁, e₂, d₀, d₁, d₂]

theorem table_gates (i : Fin blocks) (k : Fin 2) (one : Fin blocks → ℕ → Bits 1024) (two : ℕ → Bits 1024) :
    (c.table r₁ i k one two).map (·.1) = [(List.range c.first).map (· + 1), r₁, c.out.toList] := by
  unfold Chain.table
  split <;> rfl

variable {Q : Type} (F : Q → Argued)
  (key : CircuitStatement (c.circuit (2 * blocks)) rowCommitment → Q)

/-- **The instances are Flock's tables for the selected children.** For the two commitment messages of a
prover, the instance at the key of the statement selected for child `k` of block `i` is a table of the
chain's wiring, population and rows that claims instance `2i + k` alone, its ports are the ones the
verifier reads from it, and its three digests are the commitments the statement selects. `Premises.selects`
(`Statement/Registered.lean`) proves every field for the setting the verifier sets up for a selected child
(`selects_registered`, `Composed.lean`). The driver's `sameStatement` executes the same facts on a session. -/
structure Selects (r₁ : List ℕ) (stageOne : ByteArray) (stageTwo : Fin blocks → ByteArray) : Prop where
  /-- Executed by `sameStatement`: the table has the chain's wiring. -/
  wiring : ∀ (a i : Fin blocks) (k : Fin 2),
    (F (key (selected (layout c blocks r₁) stageOne (stageTwo a) i k))).table.wiring = c.wiring
  /-- Executed by `sameStatement`: the table has the chain's population. -/
  population : ∀ (a i : Fin blocks) (k : Fin 2),
    (F (key (selected (layout c blocks r₁) stageOne (stageTwo a) i k))).table.population = 2 * blocks
  /-- Executed by `sameStatement`: the table claims the child's instance alone. -/
  ids : ∀ (a i : Fin blocks) (k : Fin 2),
    (F (key (selected (layout c blocks r₁) stageOne (stageTwo a) i k))).table.ids = [2 * i.val + k.val]
  /-- Executed by `sameStatement`: the ports are the ones the verifier reads from the table. -/
  ports : ∀ (a i : Fin blocks) (k : Fin 2),
    (F (key (selected (layout c blocks r₁) stageOne (stageTwo a) i k))).table.ports =
      .ok (F (key (selected (layout c blocks r₁) stageOne (stageTwo a) i k))).ports
  /-- Executed by `sameStatement`: the table's rows are the chain's. -/
  rows : ∀ (a i : Fin blocks) (k : Fin 2),
    (F (key (selected (layout c blocks r₁) stageOne (stageTwo a) i k))).table.rows.map (·.gates) =
      [(List.range c.first).map (· + 1), r₁, c.out.toList]
  /-- Executed by `sameStatement`: the table's three digests are the ones selected for the child. -/
  commitments : ∀ (a i : Fin blocks) (k : Fin 2),
    let tb := (F (key (selected (layout c blocks r₁) stageOne (stageTwo a) i k))).table
    [rowBits 1024 (tb.commitments.getD 0 .empty), rowBits 1024 (tb.commitments.getD 1 .empty),
        rowBits 1024 (tb.commitments.getD 2 .empty)] =
      (c.table r₁ i k (Verity.Flock.Argument.first (layout c blocks r₁) stageOne)
        (second (layout c blocks r₁) stageTwo a)).map (·.2)

variable {F key}

/-- **A witness of an instance's table is a witness of the selected statement**: the table's trace lifted
into the chain, with the same salts. -/
def reading (wf : c.wellFormed = true) (small : ∀ p ∈ r₁, p < c.wiring.stride) {stageOne : ByteArray}
    {stageTwo : Fin blocks → ByteArray} (sel : Selects F key r₁ stageOne stageTwo) :
    Reading (layout c blocks r₁).design (c.circuit (2 * blocks)) (layout c blocks r₁).owner
      rowCommitment Op.eval
      (fun st => Argued.Related F (key st))
      (fun w j => (design (layout c blocks r₁)).statement () stageOne w.1 (stageTwo w.1) w.2 j) where
  ports w j := (layout c blocks r₁).ports (Verity.Flock.Argument.first (layout c blocks r₁) stageOne)
    (second (layout c blocks r₁) stageTwo w.1) j.1 j.2
  witness _ j a := ⟨c.lift (retrace a.2.trace) (2 * j.1.val + j.2.val),
    fun q => if lt : q.val < (F a.1).ports.length then a.2.blind ⟨q.val, lt⟩ else fun _ => false⟩
  holds w j a related := by
    obtain ⟨a, rfl, sound⟩ := related
    exact child_of_table wf small j.1 j.2 _ _ _ _ (sel.wiring w.1 j.1 j.2) (sel.population w.1 j.1 j.2)
      (sel.ids w.1 j.1 j.2)
      (plain_of_table (sel.wiring w.1 j.1 j.2) (sel.ids w.1 j.1 j.2) (sel.ports w.1 j.1 j.2)
        (sel.rows w.1 j.1 j.2) (table_gates j.1 j.2 _ _) (sel.commitments w.1 j.1 j.2))
      a sound

open Classical in
/-- **What two-stage SPOT over Flock concludes at a chain's layout of an accepting event**, for a prover and
`reruns` reruns. There is one extractor of exactly `reruns` reruns such that, over both samples and every
instance's live coins and extractor seed, each point once, `Extracted.Bounded` holds of what it returns for the
event `accepted`: the harm is one incorrect block or more at the extracted stage-one trace, the coverage's rate
is 31 of 32, and `⌊ε_know · |Ω|⌋` is charged to the argument for each pair of samples and selected child, at
the child's instance and the prover's reply function for it. -/
def BoundOn (p : Prover ByteArray (Fin blocks) ByteArray (Fin 2) (layout c blocks r₁).design.Child (Rounds.Reply Ask))
    (read : Reading (layout c blocks r₁).design (c.circuit (2 * blocks)) (layout c blocks r₁).owner
      rowCommitment Op.eval
      (fun st => Argued.Related F (key st))
      (fun w j => (design (layout c blocks r₁)).statement () p.first w.1 (p.second w.1) w.2 j))
    [Fintype Q] (reruns : ℕ)
    (accepted : (Fin blocks × Fin 2) × (Argued.Coins F × Argued.Seed F reruns) → Prop) : Prop :=
  ∃ E : CircuitStatement (c.circuit (2 * blocks)) rowCommitment → Argued.Seed F reruns →
      Extractor (Argued.Coins F) (Except String History) (Argued.Witness F),
    (∀ st seed oracle, (E st seed).reruns oracle = reruns) ∧
    let L := layout c blocks r₁
    let y := read.extracted E fun w j ω =>
      Argued.run F (p.base w.1 w.2 j) ω (key ((design L).statement () p.first w.1 (p.second w.1) w.2 j))
    y.Bounded (fun M => 1 ≤ L.bad M) ⟨31, 32⟩ (trials id)
      (L.first (Verity.Flock.Argument.first L p.first)) (fun i => L.second (second L p.second i) i) accepted
      (L.design.pairs.map fun w => ((L.design.selected w).map fun j =>
        ⌊Argued.error F reruns (key ((design L).statement () p.first w.1 (p.second w.1) w.2 j))
            (p.base w.1 w.2 j) *
          Fintype.card (Argued.Coins F × Argued.Seed F reruns)⌋₊).sum).sum

/-- **What two-stage SPOT over Flock concludes at a chain's layout**, for a prover and `reruns` reruns:
`BoundOn` of the abstract run's acceptance, that every selected child's run of Core's rounds is accepted. -/
def Bound (p : Prover ByteArray (Fin blocks) ByteArray (Fin 2) (layout c blocks r₁).design.Child (Rounds.Reply Ask))
    (read : Reading (layout c blocks r₁).design (c.circuit (2 * blocks)) (layout c blocks r₁).owner
      rowCommitment Op.eval
      (fun st => Argued.Related F (key st))
      (fun w j => (design (layout c blocks r₁)).statement () p.first w.1 (p.second w.1) w.2 j))
    [Fintype Q] (reruns : ℕ) : Prop :=
  BoundOn p read reruns fun u =>
    Sampled.accepts (design (layout c blocks r₁)) (fun st out => Accepted (F (key st)).setting out) ()
      (Sampled.run (design (layout c blocks r₁)) (fun prover ω st => Argued.run F prover ω (key st)) p
        (verifier id (u.1.1, u.1.2, u.2.1)) ())

section Accessors

variable {p : Prover ByteArray (Fin blocks) ByteArray (Fin 2) (layout c blocks r₁).design.Child (Rounds.Reply Ask)}
  {read : Reading (layout c blocks r₁).design (c.circuit (2 * blocks)) (layout c blocks r₁).owner
      rowCommitment Op.eval
      (fun st => Argued.Related F (key st))
      (fun w j => (design (layout c blocks r₁)).statement () p.first w.1 (p.second w.1) w.2 j)}
  [Fintype Q] {reruns : ℕ}
  {acc : (Fin blocks × Fin 2) × (Argued.Coins F × Argued.Seed F reruns) → Prop}

open Classical

/-- **The extractor `BoundOn` gives**: one function of the statement and the seed, of exactly `reruns` reruns. -/
noncomputable def BoundOn.extractor (h : BoundOn p read reruns acc) :
    CircuitStatement (c.circuit (2 * blocks)) rowCommitment → Argued.Seed F reruns →
      Extractor (Argued.Coins F) (Except String History) (Argued.Witness F) :=
  Classical.choose h

/-- What the extractor returns on each trial, for each selected child. -/
noncomputable def BoundOn.extracted (h : BoundOn p read reruns acc) :
    Extracted (layout c blocks r₁).design (Argued.Coins F × Argued.Seed F reruns) (c.circuit (2 * blocks))
      (layout c blocks r₁).owner rowCommitment Op.eval :=
  read.extracted h.extractor fun w j ω => Argued.run F (p.base w.1 w.2 j) ω
    (key ((design (layout c blocks r₁)).statement () p.first w.1 (p.second w.1) w.2 j))

/-- **The harm**: one incorrect block or more at the stage-one trace extracted over all the trials. It is fixed
by the prover and the extractor and reads no trial. -/
def BoundOn.harm (h : BoundOn p read reruns acc) : Prop :=
  1 ≤ (layout c blocks r₁).bad fun b => decide (incorrect (c.circuit (2 * blocks)) Op.eval
    (fun g => some (h.extracted.first (trials id)
      ((layout c blocks r₁).first (Verity.Flock.Argument.first (layout c blocks r₁) p.first)) g))
    (layout c blocks r₁).parent b)

theorem BoundOn.exact (h : BoundOn p read reruns acc) :
    ∀ st seed oracle, (h.extractor st seed).reruns oracle = reruns :=
  (Classical.choose_spec h).1

end Accessors

/-- **Two-stage SPOT over Flock at a chain's layout.** For a well-formed chain of sixteen pairs of
instances, its layout if `check` passes, a prover's two commitment messages and one reply function of
Core's rounds for each selected child, and finitely many instances that are Flock's tables for the selected
children (`Selects`): `Bound`. The instances' fields and `Selects` are hypotheses here; `instance_of_setting`
(`Headline.lean`) and `Premises.selects` (`Statement/Registered.lean`) prove them, and `Composed.lean` joins them. -/
theorem two_stage_chain (wf : c.wellFormed = true) (small : ∀ p ∈ r₁, p < c.wiring.stride)
    (ok : (layout c blocks r₁).check = true) (sixteen : blocks = 16) [Fintype Q] (reruns : ℕ)
    (positive : 1 ≤ reruns)
    (p : Prover ByteArray (Fin blocks) ByteArray (Fin 2) (layout c blocks r₁).design.Child (Rounds.Reply Ask))
    (sel : Selects F key r₁ p.first p.second) : Bound p (reading wf small sel) reruns :=
  two_stage_sound ((layout c blocks r₁).coverage_pairs sixteen rfl) F reruns positive key
    (design (layout c blocks r₁)) () (fun _ _ => rfl) p (reading wf small sel)
    ((layout c blocks r₁).ported_ports (Verity.Flock.Argument.first _ p.first) (second _ p.second) ok)
    ((layout c blocks r₁).tables (Verity.Flock.Argument.first _ p.first) (second _ p.second) ok)

/-! ## At a registered table -/

/-- The second row of a table: the input of an instance that is not its first port. -/
def middle (t : Table) : List ℕ := (t.rows.map (·.gates)).getD 1 []

/-- **A table whose layout the verifier accepts is a well-formed chain**, and the layout is the chain's. -/
theorem chain_of_table {t : Table} {L : PortLayout (t.chain.circuit (2 * (t.population / 2)))}
    (registered : t.layout = .ok L) :
    t.chain.wellFormed = true ∧ (∀ p ∈ middle t, p < t.chain.wiring.stride) ∧
      L = layout t.chain (t.population / 2) (middle t) := by
  obtain ⟨same, wf, -, r, rows, small⟩ := Table.layout_eq registered
  have mid : middle t = r := by simp [middle, rows]
  rw [mid]
  exact ⟨wf, small, by rw [same, rows]⟩

/-- **Two-stage SPOT over Flock at a registered table.** The verifier accepts the table's layout `L`,
`L.check` passes and the table has sixteen pairs of instances. Then for every prover and finitely many
instances that are Flock's tables for the selected children (`Selects` at the table's chain): `Bound`.
The instances' fields and `Selects` are hypotheses here: `instance_of_setting` and `Premises.selects` prove
them, and `two_stage_registered` (`Composed.lean`) is this theorem without them. -/
theorem two_stage_table {t : Table} {L : PortLayout (t.chain.circuit (2 * (t.population / 2)))}
    {key : CircuitStatement (t.chain.circuit (2 * (t.population / 2))) rowCommitment → Q}
    (registered : t.layout = .ok L) (ok : L.check = true) (sixteen : t.population / 2 = 16) [Fintype Q]
    (reruns : ℕ) (positive : 1 ≤ reruns)
    (p : Prover ByteArray (Fin (t.population / 2)) ByteArray (Fin 2)
      (layout t.chain (t.population / 2) (middle t)).design.Child (Rounds.Reply Ask))
    (sel : Selects F key (middle t) p.first p.second) :
    Bound p (reading (chain_of_table registered).1 (chain_of_table registered).2.1 sel) reruns :=
  two_stage_chain _ _ ((chain_of_table registered).2.2 ▸ ok) sixteen reruns positive p sel

end Layout

end FlockArgument
