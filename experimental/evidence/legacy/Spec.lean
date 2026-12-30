module

public import verity.protocols.Encoding

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false

namespace Exchange
open Verity (Bits Packed)

abbrev Party := String
abbrev Inputs := Party → Type

/-- An address within this one compilation. -/
structure Key where
  id : Nat
  width : Nat
  deriving DecidableEq, Repr

/-- Renumbering a message keeps its width. -/
def Key.rename (k : Key) (f : Nat → Nat) : Key := ⟨f k.id,k.width⟩

abbrev Payload (k : Key) := Bits k.width
abbrev Read (ks : List Key) := ∀ k, k ∈ ks → Option (Payload k)

/-- A pure expression with explicit dependencies. The function can only
    ask for words in that list. Its output may be any ordinary Lean type. -/
structure Expr (α : Type) where
  private mk ::
  needs : List Key
  eval : Read needs → Option α

namespace Expr
variable {α β : Type}
private def word (k : Key) : Expr (Payload k) := ⟨[k],fun r => r k (by simp)⟩

/-- Every reference follows the same address map, including those read
    by the function itself. -/
def rename (x : Expr α) (f : Nat → Nat) : Expr α where
  needs := x.needs.map (·.rename f)
  eval r := x.eval fun k h => r (k.rename f) (List.mem_map_of_mem h)

def apply (f : Expr (α → β)) (x : Expr α) : Expr β where
  needs := f.needs ++ x.needs
  eval r := do
    let g ← f.eval fun k h => r k (List.mem_append_left _ h)
    let a ← x.eval fun k h => r k (List.mem_append_right _ h)
    return g a

instance instApplicativeExpr : Applicative Expr where
  pure x := ⟨[], fun _ => some x⟩
  map f x := ⟨x.needs, fun r => (x.eval r).map f⟩
  seq f x := apply f (x ())

end Expr

structure Route where
  key : Key
  round : Nat
  sender : Party
  recipients : List Party
  deriving DecidableEq, Repr

def Route.visible (r : Route) (p : Party) := p == r.sender || r.recipients.contains p

/-- Returning none sends an explicit abort on this route. -/
inductive Source (X A : Type) where
  | challenge
  | compute (body : Expr (X → Option A))

/-- One message function and its route. Parallel messages share a round. -/
structure ScheduledMessage (I : Inputs) extends Route where
  source : Source (I sender) (Payload key)

structure Decision (X : Type) where
  before : Nat
  test : Expr (X → Bool)

structure Protocol (I : Inputs) (verifier : Party) where
  rounds : Nat := 0
  messages : Array (ScheduledMessage I) := #[]
  decisions : List (Decision (I verifier)) := []
  /-- Once flattened, the schedule no longer records which child closed a period. -/
  buildError : Option String := none

/-- Checks accumulate only while building the current period. Closing
    it moves the combined test into the schedule exactly once. -/
structure Builder (I : Inputs) (v : Party) extends Protocol I v where
  pending : Expr (I v → Bool) := pure fun _ => true

/-- Only the construction runs in StateM. It builds a fixed list before
    any local input, device reading or challenge becomes available. -/
abbrev Build (I : Inputs) (v : Party) := StateM (Builder I v)
variable {I : Inputs} {v : Party} {n : Nat}

/-- Advance one round. An empty round still advances the party input streams. -/
def advance : Build I v Unit := modify fun s => {s with rounds := s.rounds + 1}

private def append (p : Party) (to : List Party)
    (source : Source (I p) (Bits n)) : Build I v (Expr (Bits n)) := do
  let s ← get
  let k := Key.mk s.messages.size n
  let m : ScheduledMessage I := ⟨⟨k,s.rounds,p,to⟩,source⟩
  set {s with messages := s.messages.push m}
  advance
  return Expr.word k

def challenge (p : Party) (to : List Party) (width : Nat) : Build I v (Expr (Bits width)) :=
  append p to .challenge

def message? (p : Party) (to : List Party) (body : Expr (I p → Option (Bits n))) :
    Build I v (Expr (Bits n)) :=
  append p to (.compute body)

def message (p : Party) (to : List Party) (body : Expr (I p → Packed n)) :
    Build I v (Expr (Bits n)) :=
  message? p to ((fun f x => some (f x).get) <$> body)

def check (test : Expr (I v → Bool)) : Build I v Unit :=
  modify fun s => {s with pending := (fun f g x => f x && g x) <$> s.pending <*> test}

def Source.needs {X A : Type} : Source X A → List Key
  | .challenge => []
  | .compute f => f.needs

def Protocol.available (s : Protocol I v) (p : Party) (before : Nat) (k : Key) : Bool :=
  s.messages[k.id]?.any fun m => m.key == k && m.round < before && m.visible p

def Protocol.validate (s : Protocol I v) (names : List Party) : Except String Unit := do
  if let some reason := s.buildError then throw reason
  unless names.Nodup && names.all (fun p => !p.isEmpty) && names.contains v do
    throw "invalid party list"
  unless ∀ i : Fin s.messages.size, s.messages[i].key.id = i.val do throw "invalid address"
  for m in s.messages do
    unless m.round < s.rounds do throw "invalid address"
    unless names.contains m.sender && m.recipients.all names.contains do throw "unknown party"
    unless (m.sender :: m.recipients).Nodup do throw "duplicate endpoint"
    unless m.source.needs.all (s.available m.sender m.round) do throw "unavailable dependency"
  let mut start := 0
  for d in s.decisions do
    unless start ≤ d.before && d.before ≤ s.rounds do throw "invalid period boundary"
    unless d.test.needs.all (s.available v d.before) do throw "unavailable decision input"
    start := d.before
  unless !s.decisions.isEmpty && start == s.rounds do throw "missing final decision"

structure Local (X : Type) where
  outgoing : List (ScheduledMessage (fun _ => X))
  incoming : List Route
  decisions : List (Decision X)
  rounds : Nat

/-- A receive contains only the expected address and route. It never
    contains another party's input or the function producing that word. -/
def Protocol.project (s : Protocol I v) (p : Party) : Local (I p) where
  outgoing := s.messages.toList.filterMap fun m =>
    if h : m.sender = p then some ⟨m.toRoute,h ▸ m.source⟩ else none
  incoming := (s.messages.toList.filter (·.recipients.contains p)).map (·.toRoute)
  decisions := if h : v = p then h ▸ s.decisions else []
  rounds := s.rounds

end Exchange
