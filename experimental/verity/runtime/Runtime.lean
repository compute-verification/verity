import verity.runtime.Local

namespace Exchange
open Verity (Bits Message)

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

/-- Run any local algorithms for `rounds` rounds and report v's verdict.
    A party may run an algorithm other than its projection. -/
def interact (rounds : Nat) (v : Party) (algorithms : List (Σ p, Local (I p)))
    (input : ∀ p, Nat → I p) (fresh : Party → Fresh)
    (deliver : Party → History → History := fun _ => id) : Except String Run := do
  let mut state : Party → State := fun _ => {}
  let mut sent : History := []
  for t in [:rounds + 1] do
    let before := algorithms.map fun ⟨p,a⟩ => (p,a.decide t (input p (t-1)) (state p))
    let here := fun p => (before.lookup p).getD {}
    if t == rounds then return ⟨sent,here,(here v).verdict⟩
    let batch := algorithms.flatMap fun ⟨p,a⟩ => a.emit t (input p t) (fresh p) (here p)
    let after := algorithms.map fun ⟨p,a⟩ =>
      let received := deliver p (batch.filter (·.recipients.contains p))
      (p,a.receive t (here p) (batch.filter (·.sender == p)) received)
    state := fun p => (after.lookup p).getD {}
    sent := sent ++ batch.mergeSort (fun a b => a.key.id ≤ b.key.id)
  throw "missing verdict boundary"

def Protocol.simulate (s : Protocol I v) (names : List Party)
    (input : ∀ p, Nat → I p) (fresh : Party → Fresh)
    (deliver : Party → History → History := fun _ => id) : Except String Run := do
  s.validate names
  interact s.rounds v (names.map fun p => ⟨p,s.project p⟩) input fresh deliver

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
