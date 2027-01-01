module

public import verity.Projection

/-! A running endpoint suspends at its next communication. -/
@[expose] public section
set_option autoImplicit false
namespace Verity
universe u

inductive Endpoint (L V α : Type) where
  | done (result : α)
  | send (to : L) (value : V) (next : Endpoint L V α)
  | recv (fromPeer : L) (next : V → Endpoint L V α)

structure Endpoint.Delivery (L V : Type) where
  src : L
  dst : L
  value : V
  deriving DecidableEq

namespace Endpoint
variable {L V α β : Type}

def bind (p : Endpoint L V α) (f : α → Endpoint L V β) : Endpoint L V β :=
  match p with
  | .done x => f x
  | .send l v k => .send l v (k.bind f)
  | .recv l k => .recv l fun v => (k v).bind f

instance instMonad : Monad (Endpoint L V) where
  pure := .done
  bind := bind

instance instLawfulMonad : LawfulMonad (Endpoint L V) := LawfulMonad.mk'
  (id_map := by
    intro α x
    change x.bind done = x
    induction x <;> simp_all [bind])
  (pure_bind := by intros; rfl)
  (bind_assoc := by
    intro α β γ x f g
    change (x.bind f).bind g = x.bind fun a => (f a).bind g
    induction x <;> simp_all [bind])

variable {Op : Type → Type → Type u}

def handle (eval : ∀ {I O}, Op I O → (I → V) → O → V) :
    ∀ {I O}, Dataflow.LocalOp L Op I O → (I → V) → Endpoint L V (O → V)
  | _, _, .op op, x => .done (eval op x)
  | _, _, .send l, x => .send l (x ()) (.done Empty.elim)
  | _, _, .recv l, _ => .recv l fun v => .done fun _ => v

/-- Keep all and only this endpoint's sends and receives, in order. -/
def traffic [DecidableEq L] (l : L) (t : List (Delivery L V)) :=
  t.filter fun e => decide (l = e.src ∨ l = e.dst)

/-- Reconstruct the local transcript and continuation from a compact history. -/
def replay (l : L) : Endpoint L V α → List (Option V) →
    Option (List (Delivery L V) × Endpoint L V α)
  | p, [] => some ([],p)
  | .send b v k, none :: t => (replay l k t).map fun (u,q) => (⟨l,b,v⟩ :: u,q)
  | .recv a k, some v :: t => (replay l (k v) t).map fun (u,q) => (⟨a,l,v⟩ :: u,q)
  | _, _ => none

/-- The first observable result of running one endpoint. -/
inductive Next (L V α : Type) where
  | done (result : α)
  | send (to : L) (value : V)
  | recv (fromPeer : L)

def head : Endpoint L V α → Next L V α
  | .done y => .done y
  | .send b v _ => .send b v
  | .recv a _ => .recv a

section
variable [DecidableEq L] {A : L → Type}

/-- Choose only the sender. Its program fixes the recipient and message.
    Test permission before advancing either endpoint. -/
def step? (p : ∀ l, Endpoint L V (A l)) (a : L)
    (allow : Delivery L V → Bool := fun _ => true) :
    Option (Delivery L V × (∀ l, Endpoint L V (A l))) := do
  let .send b v k := p a | none
  let .recv s h := p b | none
  if a ≠ b ∧ s = a ∧ allow ⟨a,b,v⟩ then
    some (⟨a,b,v⟩, fun l =>
      if i : l = a then i.symm ▸ k else if i : l = b then i.symm ▸ h v else p l)
  else none

/-- Stop before the first disabled or refused delivery. A prefix retains
    both the traffic so far and the programs waiting at that boundary. -/
def executePrefix (p : ∀ l, Endpoint L V (A l)) (senders : List L)
    (allow : Delivery L V → Bool := fun _ => true) :
    List (Delivery L V) × (∀ l, Endpoint L V (A l)) :=
  match senders with
  | [] => ([], p)
  | a :: rest =>
    match step? p a allow with
    | none => ([], p)
    | some (e, q) =>
      let (t, r) := executePrefix q rest allow
      (e :: t, r)

/-- Restrict a delivery prefix to the events of one fixed local program.
    A completed send contributes `none`, a receive contributes `some value`.
    In particular, receiving a missing value is distinct from silence. -/
def history (l : L) (t : List (Delivery L V)) : List (Option V) :=
  (traffic l t).map fun e => if l = e.src then none else some e.value

/-- Query a local transcript, including sends. Reject wrong peers, values,
    directions, self-transfers and any continuation past a return. -/
def next? [DecidableEq V] (l : L) (p : Endpoint L V α) (h : List (Delivery L V)) :
    Option (Next L V α) := do
  let (t, q) ← replay l p (history l h)
  if t = h ∧ ∀ e ∈ h, e.src ≠ e.dst then some q.head else none

/-- Require every requested rendezvous to succeed. The final endpoints
    may still have work after the last requested delivery. -/
def execute (p : ∀ l, Endpoint L V (A l)) (senders : List L) :
    Option (List (Delivery L V) × (∀ l, Endpoint L V (A l))) :=
  let result := executePrefix p senders
  if result.1.length = senders.length then some result else none

end

/-- Run the local endpoint until it returns, keeping the peer for the
next operation. A failed rendezvous suspends the exchange. -/
def runAgainst [DecidableEq L] (here there : L) : Endpoint L V β → Endpoint L V α → Option (β × Endpoint L V α)
  | .done b, p => some (b,p)
  | .send l x q, .recv k f =>
    if here ≠ there ∧ l = there ∧ k = here then runAgainst here there q (f x) else none
  | .recv k f, .send l x p =>
    if here ≠ there ∧ l = here ∧ k = there then runAgainst here there (f x) p else none
  | _, _ => none

/-- Synchronous delivery between two peers. Preserve the delivered prefix on
    failure. A refused value (e.g. a missing answer) never reaches its peer. -/
def connect [DecidableEq L] (a b : L) (p : Endpoint L V α) (q : Endpoint L V β)
    (allow : V → Bool := fun _ => true) : List (L × V) × Option (α × β) :=
  match p, q with
  | .done x, .done y => ([], some (x, y))
  | .send t v k, .recv s h =>
    if a ≠ b ∧ t = b ∧ s = a ∧ allow v then
      let (ms, result) := connect a b k (h v) allow
      ((a,v) :: ms, result)
    else ([], none)
  | .recv s h, .send t v k =>
    if a ≠ b ∧ t = a ∧ s = b ∧ allow v then
      let (ms, result) := connect a b (h v) k allow
      ((b,v) :: ms, result)
    else ([], none)
  | _, _ => ([], none)

end Endpoint

open Dataflow.Projection

/-- One local implementation receives only its own input wires. -/
def Dataflow.Projection.startAt {I O L V : Type} {Op : Type → Type → Type u}
    {src : I → L} {out : O → L} (net : Network Op src out) (l : L)
    (eval : ∀ {X Y}, Op X Y → (X → V) → Y → V) (test : V → Bool) (x : Here src l → V) :
    Endpoint L V (Here out l → V) :=
  (net l).run (Endpoint.handle (Op := Op) (L := L) eval) test x

/-- Start each projected program with just the inputs owned here. -/
def Dataflow.Projection.start {I O L V : Type} {Op : Type → Type → Type u}
    {src : I → L} {out : O → L} (net : Network Op src out)
    (eval : ∀ {X Y}, Op X Y → (X → V) → Y → V) (test : V → Bool) (x : I → V) :=
  fun l => startAt net l eval test (localValues src x l)

/-- Project and run two peers. Inputs are restricted before starting either computation. -/
def Dataflow.runPair {I O L V : Type} {Op : Type → Type → Type u}
    [DecidableEq L] [Numbering O] (a b : L) (src : I → L) (out : O → L)
    (eval : ∀ {X Y}, Op X Y → (X → V) → Y → V) (test : V → Bool)
    (g : Program Op L I O) (x : I → V) (allow : V → Bool := fun _ => true)
    (orders : g.Orders := by deriveOrders) :
    List (L × V) × Option ((Here out a → V) × (Here out b → V)) :=
  match project? src out g orders with
  | none => ([], none)
  | some net =>
    let start := start net eval test x
    Endpoint.connect a b (start a) (start b) allow

end Verity
