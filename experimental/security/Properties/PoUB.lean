import security.Properties.Period
import verity.protocols.accounting.memory.PoUB

/-! One pass of Core's `poub` inside any protocol. The pass is open: its
    first input is the store statement a parent fixed. Every claim reads
    the joint history of `Program.play`, where the prover is an arbitrary
    table of replies. Statements only. -/
set_option autoImplicit false
namespace Verity.Properties.PoUB
open Rounds (Inputs Party Protocol Round)

/-- The parties, requests and functions `Rounds.poub` takes. -/
structure Pass (I : Inputs) (X Y Z : Type) where
  prover : Party
  attester : Party
  verifier : Party
  witness : I prover X
  seed : I attester Rounds.Message
  sample : I attester Y
  measurement : I attester Z
  receipt : X → Rounds.Message → Option Rounds.Message
  position : Y → Rounds.Message → Rounds.Message → Option Rounds.Message
  opening : X → Rounds.Message → Rounds.Message → Option Rounds.Message
  check : Z → List Rounds.Message → Bool

/-- What the attester's check reads before the opening: the parent's store
    statement, the seed, the receipt and the sampled position. -/
structure Statement where
  store : Rounds.Message
  seed : Rounds.Message
  receipt : Rounds.Message
  position : Rounds.Message

structure Opened where
  key : Statement
  opening : Rounds.Message

def Opened.args (x : Opened) : List Rounds.Message :=
  [x.key.store,x.key.seed,x.key.receipt,x.key.position,x.opening]

variable {I : Inputs} {X Y Z : Type} (a : Pass I X Y Z)

namespace Pass

def rounds : Protocol I :=
  Rounds.poub a.prover a.attester a.verifier a.witness a.seed a.sample a.measurement
    a.receipt a.position a.opening a.check

/-- g runs the pass. Local index j sits at `slot j`, and local index zero
    is the store statement, a message some earlier round of g fixed. A
    parent may have unmarked the verdict. -/
def Placed (g : Protocol I) (slot : Nat → Nat) : Prop :=
  ∀ j r, a.rounds[j]? = some r →
    ∃ label, g[slot (j+1)]? = some {r.reindex slot with output := label}

/-- The five messages the check read, taken from the joint history. -/
def read (slot : Nat → Nat) (m : Rounds.History) : Option Opened := do
  return ⟨⟨← m[slot 0]?.join,← m[slot 1]?.join,← m[slot 2]?.join,← m[slot 3]?.join⟩,
    ← m[slot 4]?.join⟩

variable {n : Nat}

/-- ⟨P,V⟩ = 1 for this pass: Core's runtime finished with history m and
    the pass's verdict is one. The prover's replies are t.reply. -/
def Accepts (g : Protocol I) (slot : Nat → Nat) (t : RunInputs I n) (m : Rounds.History) : Prop :=
  Program.play g a.prover t.input t.reply = .ok m ∧ m[slot 6]?.join = some [true]

/-- Who supplied each message of an accepted pass, and at which round.
    The attester draws the seed, the sample and the measurement at their
    own rounds. The receipt and the opening are whatever the prover said. -/
structure Run (slot : Nat → Nat) (t : RunInputs I n) (m : Rounds.History)
    (x : Opened) (y : Y) (z : Z) : Prop where
  read : read slot m = some x
  seed : t.input (slot 1) a.seed = some x.key.seed
  receipt : t.reply (slot 2) = some x.key.receipt
  sample : t.input (slot 3) a.sample = some y
  position : a.position y x.key.seed x.key.receipt = some x.key.position
  opening : t.reply (slot 4) = some x.opening
  measurement : t.input (slot 5) a.measurement = some z
  check : a.check z x.args = true

/-- Some measurement accepts this opening for this statement. -/
def opens (k : Statement) (o : Rounds.Message) : Prop :=
  ∃ z, a.check z [k.store,k.seed,k.receipt,k.position,o] = true

/-- The exceptional event of `Commitment.Binding a.opens`, as data: one
    statement with two different accepted openings. -/
structure Collision where
  key : Statement
  left : Rounds.Message
  right : Rounds.Message
  differ : left ≠ right
  first : a.opens key left
  second : a.opens key right

/-- A property of the executable check: a receipt that can be opened at
    every listed position for a store statement and a seed is the table
    of that store under that seed. -/
def Commits (positions : List Rounds.Message)
    (table : Rounds.Message → Rounds.Message → Rounds.Message) : Prop :=
  ∀ store seed receipt, (∀ q ∈ positions, ∃ o, a.opens ⟨store,seed,receipt,q⟩ o) →
    receipt = table store seed

/-- A property of the executable check: it passes only when the attester
    measured at most `limit` between releasing the seed and the receipt. -/
def Timed (elapsed : Z → Nat) (limit : Nat) : Prop :=
  ∀ z xs, a.check z xs = true → elapsed z ≤ limit

end Pass

/-- Two runs with the same replies and the same answers before round k. -/
def Agree {n : Nat} (k : Nat) (t u : RunInputs I n) : Prop :=
  ∀ i, i < k → t.reply i = u.reply i ∧
    ∀ {p : Party} {α : Type} (request : I p α), t.input i request = u.input i request

end Verity.Properties.PoUB
