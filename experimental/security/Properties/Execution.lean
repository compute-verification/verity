module

public import verity.runtime.Runtime

/-! A record of deliveries in reference replay. No wiring, requests or
    executable code are stored in it. A choice records its actual audience.
    A skip records no arguments. Direct wires can reveal partial arguments.
    A skipped turn differs from a reached turn whose reply was an abort. -/

@[expose] public section
set_option autoImplicit false
namespace Rounds
open Verity

inductive Delivery where
  | turn (index : Nat) (party : Party) (args : Option (List Message)) (reply : Option Message)
  | choice (recipients : List Party) (selected : Option Bool)
  deriving DecidableEq

abbrev Log := List Delivery

namespace Execution
variable {I : Inputs} {X Y : Type}

/-- Each party advances its own tape on reached actions, including aborts.
    The index survives projection onto a child protocol. -/
def nextTurn (h : Log) (p : Party) := h.countP fun
  | .turn _ q (some _) _ => q == p
  | _ => false

structure Answers (I : Inputs) where
  prover : Party
  input : Nat → Provider I Id
  reply : Nat → Option Message

def answer (a : Answers I) (index : Nat) {n : Nat} (op : Local I n)
    (args : Option (List Message)) : Option Message := do
  let xs ← args
  if op.party == a.prover then a.reply index else op.respond (a.input index) xs

def record (a : Answers I) {n : Nat} (op : Local I n) (args : Option (List Message)) :
    StateM Log (Option Message) := fun h =>
  let i := nextTurn h op.party
  let y := answer a i op args
  (y,h ++ [.turn i op.party args y])

def select (ps : List Party) (b : Option Bool) : StateM Log Unit := fun h =>
  ((),h ++ [.choice ps b])

/-- Use the runtime's graph interpreter with arbitrary prover replies.
    The log is for analysis. No party gets the whole log. -/
def play (a : Answers I) (g : Protocol (Local I) X Y) (x : X → Option Message) :=
  interactFlow g (fun op => op) (record a) select x

/-- Verify a projection against the very same actions, including skipped
    turns. A child retains the local indices of the parent's deliveries. -/
abbrev Read := StateT Log Option

def read (a : Answers I) {n : Nat} (op : Local I n) (args : Option (List Message)) :
    Read (Option Message) := fun h => do
  let .turn i p xs y :: rest := h | none
  guard (op.party = p ∧ args = xs ∧ answer a i op args = y)
  return (y,rest)

def choice (ps : List Party) (b : Option Bool) : Read Unit := fun h => do
  let e :: rest := h | none
  guard (e = .choice ps b)
  return ((),rest)

def replay (a : Answers I) (g : Protocol (Local I) X Y) (x : X → Option Message) :=
  interactFlow g (fun op => op) (read a) choice x

def Played (a : Answers I) (g : Protocol (Local I) X Y) (x : X → Option Message)
    (h : Log) (y : Y → Option Message) := (replay a g x).run h = some (y,[])

end Execution
end Rounds
