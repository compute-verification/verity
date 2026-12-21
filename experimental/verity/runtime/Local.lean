import verity.protocols.Spec

namespace Exchange
open Verity (Bits Message)

/-- Every delivered packet has a checked width. A zero-bit message is valid data. -/
structure Packet extends Route where
  data : Option (Payload key)

abbrev History := List Packet
abbrev Fresh := ∀ k : Key, Option (Payload k)

def lookup (h : History) (k : Key) : Option (Payload k) := do
  let m ← h.find? (·.key == k)
  if e : m.key = k then e ▸ m.data else none

def Expr.run (f : Expr α) (h : History) := f.eval fun k _ => lookup h k

def ScheduledMessage.produce {I : Inputs} [Monad M] (m : ScheduledMessage I) (x : I m.sender)
    (fresh : ∀ k : Key, M (Option (Payload k))) (h : History) : M Packet := do
  match m.source with
  | .challenge => return ⟨m.toRoute, ← fresh m.key⟩
  | .compute f => return ⟨m.toRoute, (f.run h).bind (· x)⟩

def ScheduledMessage.run {I : Inputs} (m : ScheduledMessage I) (x : I m.sender) (fresh : Fresh)
    (h : History) : Packet := m.produce (M := Id) x fresh h

inductive Fault where
  | missing | malformed
  deriving BEq, Repr

/-- Only this party sees these records. An explicit abort is a packet.
    A missing or malformed delivery produces a local fault instead. -/
structure State where
  history : History := []
  faults : List (Route × Fault) := []
  decisions : Array (Nat × Option Bool) := #[]

def State.verdict (s : State) : Option Bool := s.decisions.back?.bind Prod.snd

def Local.emit (a : Local X) (t : Nat) (x : X) (fresh : Fresh) (s : State) : History :=
  (a.outgoing.filter (·.round == t)).map fun m => m.run x fresh s.history

/-- Only one packet on the expected route is admissible. Duplicate deliveries
    invalidate that slot even if their contents agree. Ignore unrelated traffic. -/
def Local.receive (a : Local X) (t : Nat) (s : State) (own incoming : History) : State := Id.run do
  let mut next := {s with history := s.history ++ own}
  for r in a.incoming do
    if r.round != t then continue
    match incoming.filter (·.key.id == r.key.id) with
    | [] => next := {next with faults := (r,.missing) :: next.faults}
    | [m] => if m.toRoute == r then next := {next with history := next.history ++ [m]}
             else next := {next with faults := (r,.malformed) :: next.faults}
    | _ => next := {next with faults := (r,.malformed) :: next.faults}
  return next

/-- Decide at the cut, before reading any inputs of the next period.
    Incomplete evidence stays incomplete. A complete negative stays negative. -/
def Local.decide (a : Local X) (t : Nat) (input : X) (s : State) : State := Id.run do
  let mut state := s
  for d in a.decisions do
    if d.before != t then continue
    let result := do
      let prior ← if state.decisions.isEmpty then some true else state.verdict
      if !prior then return false
      guard (state.faults.isEmpty && state.history.all (·.data.isSome))
      return (← d.test.run state.history) input
    state := {state with decisions := state.decisions.push (t,result)}
  return state

end Exchange
