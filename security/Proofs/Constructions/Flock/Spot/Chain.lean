module

public import Proofs.Constructions.Flock.Spot.Argued
public import Proofs.Constructions.Flock.Statement.Registered

/-!
# A chain's layout of sixteen pairs of instances, and Flock's tables for its children

The layout of a chain of pairs (`layout`), a selected child's table read as the child (`Selected.holds`), the
instances as Flock's tables for the selected children (`Selects`, `reading`), and an accepted layout as a well-formed chain
(`chain_of_table`).
-/

@[expose] public section

set_option autoImplicit false

namespace FlockArgument

open Verity Verity.Flock.Argument Verity.Security Verity.Security.Sampled FlockSoundness FlockSoundness.Model
open Rounds (Message History)
open FlockSoundness.Refine (H512 enc512 leaf512 Dig)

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

theorem table_gates (i : Fin blocks) (k : Fin 2) (one : Fin blocks → ℕ → Bits 1024) (two : ℕ → Bits 1024) :
    (c.table r₁ i k one two).map (·.1) = [(List.range c.first).map (· + 1), r₁, c.out.toList] := by
  unfold Chain.table
  split <;> rfl

/-- **A selected child's ports are the chain's three rows for it, placed**, under the child's commitments. -/
theorem Selected.placed {i : Fin blocks} {k : Fin 2} {one : Fin blocks → ℕ → Bits 1024} {two : ℕ → Bits 1024}
    {tb : Table} {l : Ports tb.circuit.Gate 1024} (S : Selected c r₁ i k one two tb l) :
    l.map (fun e => (e.1.gates.map Fin.val, e.2)) =
      (c.table r₁ i k one two).map fun e => (e.1.map (c.wiring.place (2 * i.val + k.val)), e.2) := by
  rw [Table.ports_placed S.ids (by simpa using congrArg List.length S.rows) S.ports, S.wiring]
  have rows := S.rows
  have gates := table_gates (c := c) (r₁ := r₁) i k one two
  have digests := S.commitments
  generalize tb.rows = R at rows
  generalize c.table r₁ i k one two = T at gates digests
  rcases R with _ | ⟨x₀, _ | ⟨x₁, _ | ⟨x₂, _ | ⟨x₃, R⟩⟩⟩⟩ <;> simp at rows
  rcases T with _ | ⟨t₀, _ | ⟨t₁, _ | ⟨t₂, _ | ⟨t₃, T⟩⟩⟩⟩ <;> simp at gates digests
  simp [List.zipIdx, rows, gates, digests]

/-- **A selected child's table read as the child**: `Chain.child_holds` at a table that claims the child's instance
alone, its three rows under the child's commitments. -/
theorem Selected.holds (wf : c.wellFormed = true) (small : ∀ p ∈ r₁, p < c.wiring.stride) {i : Fin blocks}
    {k : Fin 2} {one : Fin blocks → ℕ → Bits 1024} {two : ℕ → Bits 1024} {tb : Table}
    {l : Ports tb.circuit.Gate 1024} (S : Selected c r₁ i k one two tb l)
    (a : (tb.statement l).Witness) (sound : (tb.statement l).Holds Op.eval a) :
    ((layout c blocks r₁).statement rowCommitment one two i k).Holds Op.eval
      ⟨c.lift (retrace a.trace) (2 * i.val + k.val),
        fun q => if lt : q.val < l.length then a.blind ⟨q.val, lt⟩ else fun _ => false⟩ := by
  have plain := S.placed
  obtain ⟨wiring', rows, population', ids', commitments⟩ := tb
  obtain ⟨wiring, population, ids, -⟩ := S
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

variable {Q : Type} (F : Q → Argued)
  (key : CircuitStatement (c.circuit (2 * blocks)) rowCommitment → Q)

/-- **The instances are Flock's tables for the selected children**: the instance of child `k` of block `i` is a table of
the chain claiming instance `2i + k` alone, with the verifier's ports and the selected digests. -/
def Selects (r₁ : List ℕ) (stageOne : ByteArray) (stageTwo : Fin blocks → ByteArray) : Prop :=
  ∀ (a i : Fin blocks) (k : Fin 2),
    let I := F (key (selected (layout c blocks r₁) stageOne (stageTwo a) i k))
    Selected c r₁ i k (Verity.Flock.Argument.first (layout c blocks r₁) stageOne)
      (second (layout c blocks r₁) stageTwo a) I.table I.ports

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
    exact (sel w.1 j.1 j.2).holds wf small a sound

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
