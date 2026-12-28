import Proofs.Flock.Argument.Spot.Argued

/-!
# A chain's layout of sixteen pairs of instances, and Flock's tables for its children

* `layout`: the layout of a chain of `blocks` pairs whose instances commit their first port, a row and their output.
* `child_of_table`: a table of one instance read as a child of the chain.
* `Selects`: that the instances are Flock's tables for the selected children of a chain's layout.
* `reading`: a witness of an instance's table as a witness of the selected child's statement.
* `chain_of_table`: a table whose layout the verifier accepts is a well-formed chain.
-/

set_option autoImplicit false

namespace FlockArgument

open Verity Verity.Flock.Argument Verity.Security Verity.Security.Sampled FlockSoundness FlockSoundness.Model
open Rounds (Message History)
open FlockSoundness.Refine (H512 enc512 leaf512 Dig)

variable {A R B X C₁ C₂ Blind S : Type} {Op' : ℕ → Type} {width : ℕ}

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

end Layout

end FlockArgument
