import Proofs.Flock.Chain.RefineSound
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
* `Selects`: that the instances are the children of a chain's layout, one instance of the table each.
* `two_stage_chain`: `two_stage_sound` at a checked layout of sixteen blocks of two children.

This module is a root of its own, outside `Proofs.Flock.Chain`: the deployed tree's `Verity.SamplingDesign`
(`Definitions.Core.Draw`) and Core's (`verity.protocols.proof.Sampling`) share a name, so a module importing Core's
SPOT cannot import the chain's modules that reach the deployed one (`Collisions`, `Complete`, `PlacedSetup`).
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

namespace FlockChain

open Verity Verity.Flock.Argument Verity.Security Verity.Security.Sampled FlockSoundness FlockSoundness.Model
open Rounds (Message History)
open FlockSoundness.Refine (H512 enc512 leaf512 Dig)

local instance : Inhabited Dig := ⟨H512 []⟩

universe v

/-- **What one selected statement fixes**, and what knowledge soundness at Core's run asks of it: its setting
and the verifier's first message, the setting's scope, the executable's table and ports with their place in
the setting's statement, that the rows open, and that Core's runs are plays of the table's game.

From the executable's accepts, `Premises.scope`, `Premises.placed` and `Premises.opens`
(`Chain/RunPremises.lean`) give `scope`, `placed` and `opens` with its `salt`. No theorem gives `simulates`:
it is unproved. -/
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

variable {Q S : Type} (F : Q → Instance)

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
/-- **Flock at Core's run is knowledge sound over the selected statements.** A statement is proved by the
instance at its `key`, on that instance's own coins. -/
theorem knowledge_sound [Fintype Q] (key : S → Q) (reruns : ℕ) (positive : 1 ≤ reruns) :
    KnowledgeSound (Seed := Seed F reruns) (fun st => Related F (key st)) id
      (fun prover ω st => run F prover ω (key st)) (fun st out => Accepted (F (key st)).setting out)
      (fun Ex => ∀ st seed oracle, (Ex st seed).reruns oracle = reruns)
      (fun prover st event => Claims.Pr event ≤ error F reruns (key st) prover) := by
  obtain ⟨E, exact, sound⟩ := KnowledgeSound.apart (Related F) (fun q prover ω => runAt (F q).setting (F q).first prover ω)
    (fun q out => Accepted (F q).setting out) reruns (error F reruns) fun q =>
    session_knowledge_sound (F q).scope (F q).first (fun a => Related F q a)
      (fun z => ⟨q, (F q).placed.witness (F q).ports (F q).salt z⟩)
      (fun _ satisfied => ⟨_, rfl, (F q).placed.holds (F q).ports (F q).salt (F q).opens satisfied⟩)
      (F q).simulates reruns positive
  exact ⟨fun st => E (key st), fun st => exact (key st), fun prover st => sound prover (key st)⟩

end Instance

variable {A R B X C₁ C₂ Blind S : Type} {Op' : ℕ → Type} {width : ℕ}

open Classical in
/-- **Two-stage SPOT over Flock at Core's run.** Finitely many instances `F` prove the selected statements,
the statement `st` by the instance at `key st`; a SPOT prover runs one reply function of Core's rounds for each selected child. The
experiment is uniform: both samples, and for every instance its live coins and the extractor's `reruns`
coin vectors, each point once. Then `Extracted.Bounded` holds of what Flock's extractor returns, and what is
charged to the argument is, for each pair of samples and selected child, `⌊ε_know · |Ω|⌋` at the child's
statement and prover, `Ω` the coins and seeds. `read` says how a statement of a Flock table is a statement
about one child of the circuit `D`. -/
theorem two_stage_sound {s : SamplingDesign A R B} {harmful : (B → Bool) → Prop} {δ : ErrorRate}
    (coverage : Coverage s harmful δ) {Q : Type} [Fintype Q] (F : Q → Instance) (reruns : ℕ)
    (positive : 1 ≤ reruns) (key : S → Q) {D : CircuitDescription Op'} {eval : ∀ {n}, Op' n → Bits n → Bool}
    {commit : Commitment Blind width} (d : Design X C₁ A C₂ R s.Child S) (x : X)
    (needs : ∀ a r, d.selected x a r = s.selected (a, r)) (p : Prover C₁ A C₂ R s.Child (Rounds.Reply Ask))
    (read : Reading s D commit eval (fun st => Instance.Related F (key st)) fun w j =>
      d.statement x p.first w.1 (p.second w.1) w.2 j)
    {parent : B → D.Gate → Prop} (ρ : Refinement s D parent read.child read.ports)
    (tables : Tables s D parent read.ports) :
    ∃ E : S → Instance.Seed F reruns → Extractor (Instance.Coins F) (Except String History) (Instance.Witness F),
      (∀ st seed oracle, (E st seed).reruns oracle = reruns) ∧
      let y := read.extracted E fun w j ω =>
        Instance.run F (p.base w.1 w.2 j) ω (key (d.statement x p.first w.1 (p.second w.1) w.2 j))
      let accepted := fun u : (A × R) × (Instance.Coins F × Instance.Seed F reruns) =>
        Sampled.accepts d (fun st out => Accepted (F (key st)).setting out) x
          (Sampled.run d (fun prover ω st => Instance.run F prover ω (key st)) p (verifier id (u.1.1, u.1.2, u.2.1)) x)
      y.Bounded parent harmful δ (trials id) tables.one tables.two accepted
        (s.pairs.map fun w => ((s.selected w).map fun j =>
          ⌊Instance.error F reruns (key (d.statement x p.first w.1 (p.second w.1) w.2 j)) (p.base w.1 w.2 j) *
            Fintype.card (Instance.Coins F × Instance.Seed F reruns)⌋₊).sum).sum :=
  Sampled.two_stage_sound coverage (Instance.knowledge_sound F key reruns positive) d x needs p
    (fun _ _ _ _ event bound => hits_le_of_pr id event bound)
    read ρ tables

/-! ## At a chain's layout -/

section Layout

variable {c : Chain} {n : ℕ}

/-- A trace of a table's circuit as a trace of `n` independent instances of the chain's wiring: the same
gates, where the two circuits are one. -/
def retrace {tb : Table} (τ : tb.circuit.Trace) : (c.wiring.circuit n).Trace := fun g =>
  if lt : g.val < tb.circuit.size then τ ⟨g.val, lt⟩ else false

/-- **A table of one instance read as a child of the chain**: `Chain.holds` at a table whose wiring and
population are the chain's and whose one claimed instance is `h`. -/
theorem holds_of_table (wf : c.wellFormed = true) {h : ℕ} (lt : h < n) (tb : Table)
    (l : Ports tb.circuit.Gate 1024) (wiring : tb.wiring = c.wiring) (population : tb.population = n)
    (ids : tb.ids = [h]) (sc : CircuitStatement (c.circuit n) rowCommitment)
    (inside : ∀ g, sc.inside g →
      g.val / c.wiring.stride = h ∧ c.borrowed h (g.val % c.wiring.stride) = false)
    (length : sc.ports.length = l.length)
    (ports : ∀ i : Fin sc.ports.length, (sc.ports.get i).2 = (l.get (i.cast length)).2 ∧
      ∃ r : List ℕ, (∀ p ∈ r, p < c.wiring.stride) ∧
        (sc.ports.get i).1.gates.map Fin.val = r.map (c.place h) ∧
        (l.get (i.cast length)).1.gates.map Fin.val = r.map (c.wiring.place h))
    (a : (tb.statement l).Witness) (sound : (tb.statement l).Holds Op.eval a) :
    sc.Holds Op.eval ⟨c.lift (retrace a.trace) h,
      fun i => if lt : i.val < l.length then a.blind ⟨i.val, lt⟩ else fun _ => false⟩ := by
  obtain ⟨wiring', rows, population', ids', commitments⟩ := tb
  simp only at wiring population ids
  subst wiring population ids
  have same : (retrace a.trace : (c.wiring.circuit population').Trace) = a.trace := by
    funext g
    simp only [retrace, g.isLt, dite_true]
  have blinds : (fun i : Fin sc.ports.length =>
      if lt : i.val < l.length then a.blind ⟨i.val, lt⟩ else fun _ => false) = fun i => a.blind (i.cast length) := by
    funext i
    have lt : i.val < l.length := length ▸ i.isLt
    simp only [lt, dite_true]
    rfl
  rw [same, blinds]
  refine Chain.holds wf lt _ sc (fun g own => ?_) length ports a sound
  obtain ⟨at_, free⟩ := inside g own
  refine ⟨at_, free, ?_⟩
  show [h].contains (g.val / c.wiring.stride) = true
  rw [at_]
  simp

variable (L : PortLayout (c.circuit n)) {Q : Type} (F : Q → Instance)
  (key : CircuitStatement (c.circuit n) rowCommitment → Q)

/-- The instance of the chain that is child `j`: block `j.1`'s first or second. -/
def instanceOf (j : L.design.Child) : ℕ := 2 * j.1.val + j.2.val

/-- **The instances are the children of the layout.** For the two commitment messages of a prover, the
instance at the key of each selected statement is a table of the chain's wiring and population that claims
the one instance of the child, the child's gates are that instance's without the positions it borrows, and
the statement's ports are the table's: the same positions under the same commitments. None is proved: the
driver's `sameStatement` executes each on a session. -/
structure Selects (stageOne : ByteArray) (stageTwo : Fin L.blocks → ByteArray) : Prop where
  /-- Executed by `sameStatement`: the child's instance is one of the population. -/
  bound : ∀ j, instanceOf L j < n
  /-- Executed by `sameStatement`: the table has the chain's wiring. -/
  wiring : ∀ (a : Fin L.blocks) (j : L.design.Child), (F (key (selected L stageOne (stageTwo a) j.1 j.2))).table.wiring = c.wiring
  /-- Executed by `sameStatement`: the table has the chain's population. -/
  population : ∀ (a : Fin L.blocks) (j : L.design.Child), (F (key (selected L stageOne (stageTwo a) j.1 j.2))).table.population = n
  /-- Executed by `sameStatement`: the table claims the child's instance alone. -/
  ids : ∀ (a : Fin L.blocks) (j : L.design.Child), (F (key (selected L stageOne (stageTwo a) j.1 j.2))).table.ids = [instanceOf L j]
  /-- Executed by `sameStatement`: the child's gates are its instance's, none borrowed. -/
  child : ∀ (j : L.design.Child) (g : (c.circuit n).Gate), L.child j.1 j.2 g → g.val / c.wiring.stride = instanceOf L j ∧
    c.borrowed (instanceOf L j) (g.val % c.wiring.stride) = false
  /-- Executed by `sameStatement`: the statement and the table have as many ports. -/
  length : ∀ (a : Fin L.blocks) (j : L.design.Child), (selected L stageOne (stageTwo a) j.1 j.2).ports.length =
    (F (key (selected L stageOne (stageTwo a) j.1 j.2))).ports.length
  /-- Executed by `sameStatement`: each port has the table's commitment and the table's positions. -/
  ports : ∀ (a : Fin L.blocks) (j : L.design.Child) (i : Fin (selected L stageOne (stageTwo a) j.1 j.2).ports.length),
    ((selected L stageOne (stageTwo a) j.1 j.2).ports.get i).2 =
        ((F (key (selected L stageOne (stageTwo a) j.1 j.2))).ports.get (i.cast (length a j))).2 ∧
      ∃ r : List ℕ, (∀ p ∈ r, p < c.wiring.stride) ∧
        ((selected L stageOne (stageTwo a) j.1 j.2).ports.get i).1.gates.map Fin.val =
          r.map (c.place (instanceOf L j)) ∧
        ((F (key (selected L stageOne (stageTwo a) j.1 j.2))).ports.get (i.cast (length a j))).1.gates.map
          Fin.val = r.map (c.wiring.place (instanceOf L j))

variable {L F key}

/-- **A witness of an instance's table is a witness of the selected statement**: the table's trace lifted
into the chain, with the same salts. -/
def reading (wf : c.wellFormed = true) {stageOne : ByteArray} {stageTwo : Fin L.blocks → ByteArray}
    (sel : Selects L F key stageOne stageTwo) :
    Reading L.design (c.circuit n) rowCommitment Op.eval (fun st => Instance.Related F (key st))
      (fun w j => (design L).statement () stageOne w.1 (stageTwo w.1) w.2 j) where
  child j := L.child j.1 j.2
  ports w j := L.ports (Verity.Flock.Argument.first L stageOne) (second L stageTwo w.1) j.1 j.2
  witness _ j a := ⟨c.lift (retrace a.2.trace) (instanceOf L j),
    fun i => if lt : i.val < (F a.1).ports.length then a.2.blind ⟨i.val, lt⟩ else fun _ => false⟩
  holds w j a related := by
    obtain ⟨a, rfl, sound⟩ := related
    exact holds_of_table wf (sel.bound j) _ _ (sel.wiring w.1 j) (sel.population w.1 j) (sel.ids w.1 j)
      (selected L stageOne (stageTwo w.1) j.1 j.2) (sel.child j) (sel.length w.1 j) (sel.ports w.1 j) a sound

open Classical in
/-- **Two-stage SPOT over Flock at a chain's layout.** For a well-formed chain and a checked layout of
sixteen blocks of two children, a prover's two commitment messages and one reply function of Core's rounds
for each selected child, and finitely many instances that are the layout's children (`Selects`): over both
samples and every instance's live coins and extractor seed, `Extracted.Bounded` holds of what Flock's
extractor returns, with one incorrect block or more as the harm, 31 of 32 as the coverage's rate, and
`⌊ε_know · |Ω|⌋` charged to the argument for each pair of samples and selected child. What is not proved:
`Selects`, and each instance's `simulates`. Each instance's `scope`, `placed` and `opens` are the caller's:
`premises_of_setting` (`Chain/RunPremises.lean`) proves them from the executable's accepts, in an environment
this module cannot import, because it holds the deployed tree's `Verity.SamplingDesign` and this one Core's. -/
theorem two_stage_chain (wf : c.wellFormed = true) (ok : L.check = true) (blocks : L.blocks = 16)
    (children : L.children = 2) [Fintype Q] (reruns : ℕ) (positive : 1 ≤ reruns)
    (p : Prover ByteArray (Fin L.blocks) ByteArray (Fin L.children) L.design.Child (Rounds.Reply Ask))
    (sel : Selects L F key p.first p.second) :
    ∃ E : CircuitStatement (c.circuit n) rowCommitment → Instance.Seed F reruns →
        Extractor (Instance.Coins F) (Except String History) (Instance.Witness F),
      (∀ st seed oracle, (E st seed).reruns oracle = reruns) ∧
      let y := (reading wf sel).extracted E fun w j ω =>
        Instance.run F (p.base w.1 w.2 j) ω (key ((design L).statement () p.first w.1 (p.second w.1) w.2 j))
      let accepted := fun u : (Fin L.blocks × Fin L.children) × (Instance.Coins F × Instance.Seed F reruns) =>
        Sampled.accepts (design L) (fun st out => Accepted (F (key st)).setting out) ()
          (Sampled.run (design L) (fun prover ω st => Instance.run F prover ω (key st)) p
            (verifier id (u.1.1, u.1.2, u.2.1)) ())
      y.Bounded L.parent (fun M => 1 ≤ L.bad M) ⟨31, 32⟩ (trials id) (L.first (Verity.Flock.Argument.first L p.first))
        (fun i => L.second (second L p.second i) i) accepted
        (L.design.pairs.map fun w => ((L.design.selected w).map fun j =>
          ⌊Instance.error F reruns (key ((design L).statement () p.first w.1 (p.second w.1) w.2 j))
              (p.base w.1 w.2 j) *
            Fintype.card (Instance.Coins F × Instance.Seed F reruns)⌋₊).sum).sum :=
  two_stage_sound (L.coverage_pairs blocks children) F reruns positive key (design L) ()
    (fun _ _ => rfl) p (reading wf sel)
    (L.refinement (Verity.Flock.Argument.first L p.first) (second L p.second) ok)
    (L.tables (Verity.Flock.Argument.first L p.first) (second L p.second) ok)

end Layout

end FlockChain
