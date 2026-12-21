import verity.Message.Basic

namespace Exchange
open Verity (Bits Message)

abbrev Party := String
abbrev Inputs := Party → Type

/-- An address within this one compilation. -/
structure Key where
  id : Nat
  width : Nat
  deriving DecidableEq, Repr

abbrev Payload (k : Key) := Bits k.width
abbrev Read (ks : List Key) := ∀ k, k ∈ ks → Option (Payload k)

/-- A pure expression with explicit dependencies. The function can only
    ask for words in that list. Its output may be any ordinary Lean type. -/
structure Expr (α : Type) where
  private mk ::
  needs : List Key
  eval : Read needs → Option α

namespace Expr
private def word (k : Key) : Expr (Payload k) := ⟨[k],fun r => r k (by simp)⟩

def apply (f : Expr (α → β)) (x : Expr α) : Expr β where
  needs := f.needs ++ x.needs
  eval r := do
    let g ← f.eval fun k h => r k (List.mem_append_left _ h)
    let a ← x.eval fun k h => r k (List.mem_append_right _ h)
    return g a

instance : Applicative Expr where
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

structure Round (I : Inputs) extends Route where
  source : Source (I sender) (Payload key)

structure Decision (X : Type) where
  before : Nat
  test : Expr (X → Bool)

structure Protocol (I : Inputs) (verifier : Party) where
  rounds : Nat := 0
  messages : Array (Round I) := #[]
  decisions : List (Decision (I verifier)) := []

/-- Checks accumulate only while building the current period. Closing
    it moves the combined test into the schedule exactly once. -/
structure Builder (I : Inputs) (v : Party) extends Protocol I v where
  pending : Expr (I v → Bool) := pure fun _ => true

/-- Only the construction runs in StateM. It builds a fixed list before
    any local input, device reading or challenge becomes available. -/
abbrev Build (I : Inputs) (v : Party) := StateM (Builder I v)
variable {I : Inputs} {v : Party} {n : Nat}

private def append (p : Party) (to : List Party)
    (source : Source (I p) (Bits n)) : Build I v (Expr (Bits n)) := do
  let s ← get
  let k := Key.mk s.messages.size n
  let m : Round I := ⟨⟨k,s.rounds,p,to⟩,source⟩
  set {s with rounds := s.rounds + 1, messages := s.messages.push m}
  return Expr.word k

def challenge (p : Party) (to : List Party) (width : Nat) : Build I v (Expr (Bits width)) :=
  append p to .challenge

def message? (p : Party) (to : List Party) (body : Expr (I p → Option (Bits n))) :
    Build I v (Expr (Bits n)) :=
  append p to (.compute body)

def message (p : Party) (to : List Party) (body : Expr (I p → Message n)) :
    Build I v (Expr (Bits n)) :=
  message? p to ((fun f x => some (f x).get) <$> body)

def check (test : Expr (I v → Bool)) : Build I v Unit :=
  modify fun s => {s with pending := (fun f g x => f x && g x) <$> s.pending <*> test}

/-- Both children start at the same round. Close periods outside parallel. -/
def parallel (a b : Build I v Unit) : Build I v Unit := do
  let start := (← get).rounds
  a
  let stop := (← get).rounds
  modify fun s => {s with rounds := start}
  b
  modify fun s => {s with rounds := max stop s.rounds}

/-- Close this period. The next one can still refer to earlier messages. -/
def checkpoint : Build I v Unit := modify fun s =>
  {s with decisions := s.decisions ++ [⟨s.rounds,s.pending⟩], pending := pure fun _ => true}

def buildWith (body : Build I v α) : α × Protocol I v :=
  let (x,s) := (body <* checkpoint).run {}
  (x,s.toProtocol)

def build (body : Build I v Unit) : Protocol I v := (buildWith body).2

def Source.needs : Source X A → List Key
  | .challenge => []
  | .compute f => f.needs

/-- Move challenge generation to a different party. The previous issuer
    now receives the challenge. This operation alone does not give recursion. -/
def Protocol.issueFrom (s : Protocol I v) (old new : Party) : Protocol I v :=
  {s with messages := s.messages.map fun m =>
    match m.source with
    | .challenge =>
      if m.sender == old && old != new then
        ⟨{m.toRoute with sender := new, recipients := old :: m.recipients.erase new},.challenge⟩
      else m
    | .compute _ => m}

def Protocol.available (s : Protocol I v) (p : Party) (before : Nat) (k : Key) : Bool :=
  s.messages[k.id]?.any fun m => m.key == k && m.round < before && m.visible p

def Protocol.validate (s : Protocol I v) (names : List Party) : Except String Unit := do
  unless names.Nodup && names.all (fun p => !p.isEmpty) && names.contains v do
    throw "invalid party list"
  for m in s.messages, id in [:s.messages.size] do
    unless m.key.id == id && m.round < s.rounds do throw "invalid address"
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
  outgoing : List (Round (fun _ => X))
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
