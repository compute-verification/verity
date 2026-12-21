import verity.Exchange.Schedule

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

def Round.produce {I : Inputs} [Monad M] (m : Round I) (x : I m.sender)
    (fresh : ∀ k : Key, M (Option (Payload k))) (h : History) : M Packet := do
  match m.source with
  | .challenge => return ⟨m.toRoute, ← fresh m.key⟩
  | .compute f => return ⟨m.toRoute, (f.run h).bind (· x)⟩

def Round.run {I : Inputs} (m : Round I) (x : I m.sender) (fresh : Fresh)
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

/-- A transport supplies authenticated, invocation-scoped batches for this
    party. On deadline it returns the available subset. Only the transport
    performs IO. A sender that aborts one message still runs its other rounds. -/
def Local.run [Monad M] (a : Local X) (input : Nat → M X)
    (fresh : ∀ k : Key, M (Option (Payload k)))
    (exchange : Nat → History → List Route → M History)
    (publish : Nat → Option Bool → M Unit) : M State := do
  let mut s := State.mk [] [] #[]
  -- Round zero supplies setup even in a message-free protocol.
  let mut x ← input 0
  for t in [:a.rounds + 1] do
    let next := a.decide t x s
    for i in [s.decisions.size:next.decisions.size] do
      if let some (_,b) := next.decisions[i]? then publish t b
    if t == a.rounds then return next
    if t > 0 then x ← input t
    let sent ← (a.outgoing.filter (·.round == t)).mapM fun m => m.produce x fresh next.history
    let delivered ← exchange t sent (a.incoming.filter (·.round == t))
    s := a.receive t next sent delivered
  return s

variable {I : Inputs} {v : Party}

def Protocol.compile (s : Protocol I v) (names : List Party) (p : Party) :
    Except String (Local (I p)) := do
  s.validate names
  unless names.contains p do throw "unknown local party"
  return s.project p

/-- Test harness. Only the harness sees the entire transcript. All parties
    emit before any party receives the current batch. -/
structure Run where
  sent : History
  localState : Party → State
  verdict : Option Bool

def Protocol.simulate (s : Protocol I v) (names : List Party)
    (input : ∀ p, Nat → I p) (fresh : Party → Fresh)
    (deliver : Party → History → History := fun _ => id) : Except String Run := do
  s.validate names
  let algorithms := names.map fun p => (⟨p,s.project p⟩ : Σ p, Local (I p))
  let mut state : Party → State := fun _ => {}
  let mut sent : History := []
  for t in [:s.rounds + 1] do
    let before := algorithms.map fun ⟨p,a⟩ => (p,a.decide t (input p (t-1)) (state p))
    let here := fun p => (before.lookup p).getD {}
    if t == s.rounds then return ⟨sent,here,(here v).verdict⟩
    let batch := algorithms.flatMap fun ⟨p,a⟩ => a.emit t (input p t) (fresh p) (here p)
    let after := algorithms.map fun ⟨p,a⟩ =>
      let received := deliver p (batch.filter (·.recipients.contains p))
      (p,a.receive t (here p) (batch.filter (·.sender == p)) received)
    state := fun p => (after.lookup p).getD {}
    sent := sent ++ batch.mergeSort (fun a b => a.key.id ≤ b.key.id)
  throw "missing verdict boundary"

/-- Run a two-party prefix with live challenges. The prover's current
    messages are persisted before the verifier asks for the next coin. -/
def Protocol.drive (s : Protocol I v) (p : Party) (x : I p) (y : I v)
    (record : ∀ k : Key, Payload k → IO Unit)
    (fresh : ∀ k : Key, IO (Option (Payload k))) : IO State := do
  let a ← IO.ofExcept (s.compile [p,v] p)
  let b ← IO.ofExcept (s.compile [p,v] v)
  let state ← IO.mkRef ({} : State)
  b.run (fun _ => pure y) fresh (fun t outgoing _ => do
    let before ← state.get
    let replies := a.emit t x (fun _ => none) before
    for msg in replies do
      if let some word := msg.data then record msg.key word
    state.set (a.receive t before replies outgoing)
    return replies) (fun _ _ => pure ())

/-- Deterministic replay supplies challenges in chronological order,
    resolving ties by their position in the compiled protocol. -/
def Protocol.tape (s : Protocol I v) (words : List (Σ n, Bits n)) : Except String Fresh := do
  let challenges := s.messages.toList.filterMap fun m => match m.source with
    | .challenge => some m.toRoute
    | .compute _ => none
  let order := challenges.mergeSort (fun a b => a.round < b.round || (a.round == b.round && a.key.id ≤ b.key.id))
  unless order.length == words.length do throw "challenge count"
  let mut tape : History := []
  for r in order, ⟨n,x⟩ in words do
    if h : n = r.key.width then
      tape := ⟨r,some (x ∘ Fin.cast h.symm)⟩ :: tape
    else throw "challenge width"
  return lookup tape

end Exchange
