module

public import verity.protocols.Dataflow

@[expose] public section

set_option autoImplicit false
namespace Rounds
open Verity
universe u
variable {Op : Nat → Type u} {I : Inputs} {X Y : Type} {m : Type → Type} [Monad m]

/-- The provider is invoked once per reached request. It can sample fresh
    randomness or read a clock. An unavailable input aborts this branch. -/
abbrev Provider (I : Inputs) (m : Type → Type) := ∀ {p α}, I p α → m (Option α)

/-- An endpoint can supply only its own private inputs. -/
abbrev LocalProvider (I : Inputs) (p : Party) (m : Type → Type) :=
  ∀ {α}, I p α → m (Option α)

def PrivateInput.respond {p : Party} {α : Type} (input : PrivateInput I p α)
    (provide : LocalProvider I p m) (f : α → List Message → Option Message)
    (xs : List Message) : m (Option Message) :=
  match input, f with
  | .none, f => pure <| f () xs
  | .ask request, f => do return (← provide request).bind (fun x => f x xs)
  | .whenActive request active, f => do
    if active xs then return (← provide request).bind (fun x => f (some x) xs)
    else return f Option.none xs

def Protocol.Op.respond {n : Nat} (a : Protocol.Op I .any n) (provide : LocalProvider I a.party m)
    (xs : List Message) : m (Option Message) :=
  match a with
  | .atParty _ input f => input.respond provide f xs

/-- One turn on a party's own channel. A missing delivery skips the turn.
    A reached turn always returns a reply, including an explicit abort. -/
structure Channel (m : Type → Type) where
  receive : (arity : Nat) → m (Option (Vector Message arity))
  send : Option Message → m Unit
  choose : m (Option Bool)

def Protocol.Op.runAt {n : Nat} (a : Protocol.Op I .any n) (p : Party) (supply : LocalProvider I p m)
    (port : Channel m) : m Unit := do
  if h : a.party = p then
    let some xs ← port.receive n | return
    port.send (← a.respond (h.symm ▸ supply) xs.toList)

/-- A selector is a one-bit message. A malformed or unavailable one
    disables both arms. Its descendants receive missing results. -/
def selectorBit : Option Message → Option Bool
  | some [b] => some b
  | _ => none

/-- Routing and projection agree on who needs each control decision. -/
def participants (action : ∀ {n}, Op n → Protocol.Op I .any n) (ops : List (Σ n, Op n)) : List Party :=
  (ops.map fun op => (action op.2).party).eraseDups

/-- A party in either arm needs to know whether it acts. The caller
    delivers just the decision to these parties, including on failure.
    No one is added merely for appearing before or after the choice. -/
def branch (action : ∀ {n}, Op n → Protocol.Op I .any n)
    (deliver : List Party → Option Bool → m Unit) {k : Nat}
    (arms : Unit → List (Σ n, Op n)) (test : Option Message)
    (yes no : Unit → m (Fin k → Option Message)) : m (Fin k → Option Message) := do
  let b := selectorBit test
  deliver (participants action (arms ())) b
  match b with
  | some true => yes ()
  | some false => no ()
  | none => return fun _ => none

/-- Materialize the result before any consumer runs. A missing input
    suppresses all outputs just as it suppresses a single round. -/
def localResults {n : Nat} {k : Type} (f : WireFn n k) (args : Fin n → Option Message) :
    m (Thunk (k → Option Message)) := do
  let some xs := (Vector.ofFn args).mapM id | return .pure fun _ => none
  let values := f xs.get
  return .pure (some ∘ values.get)

/-- Project by interpreting the same control flow with no message store.
    Remote actions and local expressions require no endpoint traffic.
    Only parties that could act in an arm receive its decision. -/
def runParty (g : Protocol I X Y) (p : Party)
    (supply : LocalProvider I p m) (port : Channel m) : m Unit := do
  let _ ← g.foldActions (V := Unit)
    (fun a _ => a.runAt p supply port)
    (fun _ _ => pure (.pure fun _ => ()))
    (fun arms _ yes no => do
      if (participants (fun a => a) (arms ())).contains p then
        match ← port.choose with
        | some true => return ← yes ()
        | some false => return ← no ()
        | none => pure fun _ => ()
      else pure fun _ => ())
    (fun _ => ())

/-- The graph owns the wiring. The handler gets just this action and its
    ordered arguments. A missing dependency suppresses the request. -/
def interactFlow {W : Nat → Type → Type} (p : Dataflow (Instruction Op W) X Y) (action : ∀ {n}, Op n → Protocol.Op I .any n)
    (reply : ∀ {n}, Protocol.Op I .any n → Option (List Message) → m (Option Message))
    (deliver : List Party → Option Bool → m Unit) (x : X → Option Message)
    (localOp : ∀ {n k}, W n k → WireFn n k := by exact fun f => f) : m (Y → Option Message) :=
  p.foldActions (fun op args => reply (action op) ((List.ofFn args).mapM id))
    (fun f => localResults (localOp f)) (branch action deliver) x

/-- Connect party channels, including skips. Only an actual delivery may
    yield a reply. The router supplies no private inputs. It evaluates
    local bindings and sees their arguments, so its state is private
    to the implementation. Do not expose it as a public transcript. -/
def route (g : Protocol I X Y)
    (turn : Party → Option (List Message) → m (Option Message))
    (deliver : List Party → Option Bool → m Unit) (x : X → Option Message) :
    m (Y → Option Message) :=
  interactFlow g (fun a => a) (fun a xs => do
    let answer ← turn a.party xs
    return if xs.isSome then answer else none) deliver x

def runFlow {W : Nat → Type → Type} (p : Dataflow (Instruction Op W) X Y)
    (provide : Provider I m) (deliver : List Party → Option Bool → m Unit)
    (x : X → Option Message)
    (action : ∀ {n}, Op n → Protocol.Op I .any n := by exact fun op => op)
    (localOp : ∀ {n k}, W n k → WireFn n k := by exact fun f => f) : m (Y → Option Message) :=
  interactFlow p action (fun a xs => match xs with
    | none => pure none
    | some values => a.respond provide values) deliver x localOp

end Rounds
