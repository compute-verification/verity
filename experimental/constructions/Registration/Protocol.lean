module

public import verity.protocols.Dataflow

/-! The log, the verifier's fold of it, and the protocol as one graph of Core's with two inputs, the log
    and a period's declaration. The entries' rules and how bits spell a log are parameters (`Scheme`).
    Core lacks a caller: `Rounds.period` hands each child the declaration alone. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.Registration
open Verity Rounds

/-- The hash, the entries and their rules. `E` is an entry, `S` what the verifier has folded of
    the entries so far, `T` a text that is hashed and `H` a digest. The two laws are of the texts:
    an entry's text determines it, and none is the genesis's. -/
structure Scheme (E S T H : Type) where
  hash : T → H
  /-- The text whose digest is the empty log's head. -/
  genesis : T
  /-- The text whose digest names an entry. -/
  text : E → T
  /-- The head an entry names: the digest of the entry before it. -/
  previous : E → H
  start : S
  /-- An entry's own rule after the entries before it: the state with it, or a refusal. -/
  admit : S → E → Option S
  /-- The whole log's rule, once every entry is admitted. -/
  complete : S → Bool
  /-- A declaration cites as registered only what the log registers. -/
  cited : S → Message → Bool
  /-- The log a message spells. -/
  read : Message → Option (List E)
  text_inj : ∀ e e', text e = text e' → e = e'
  genesis_ne : ∀ e, genesis ≠ text e

variable {E S T H : Type} [DecidableEq H] (R : Scheme E S T H)

/-- One entry after a head and a state: it names that head and its rule admits it. -/
def step : H × S → E → Option (H × S)
  | (head, s), e => if R.previous e = head then (R.admit s e).map fun t => (R.hash (R.text e), t) else none

/-- The fold of a log from the genesis: its head and its state, where every entry passes. -/
def fold (log : List E) : Option (H × S) := log.foldlM (step R) (R.hash R.genesis, R.start)

/-- **The log check**: the fold, where the folded log is complete. -/
def folded (log : List E) : Option (H × S) := (fold R log).filter fun x => R.complete x.2

/-- What a log's message registers: its head and state, where it spells an accepted log. -/
def view (log : Message) : Option (H × S) := (R.read log).bind (folded R)

/-- **The verifier's check** of a log and a declaration: the log is accepted, and the declaration
    cites only what it registers. -/
def accepts (log declaration : Message) : Bool := (view R log).any fun x => R.cited x.2 declaration

/-- **The protocol**: one turn of the verifier's on the graph's two inputs, the log and a
    period's declaration. That the log is sent first, at setup, is the caller's to enforce. -/
def graph {I : Inputs} (v : Party) : Protocol (Local I) (Fin 2) Unit :=
  .letOp (.action (n := 2) (.test v fun xs => match xs with
    | [log, declaration] => accepts R log declaration
    | _ => false)) id (.ret Sum.inr)

end Constructions.Registration
