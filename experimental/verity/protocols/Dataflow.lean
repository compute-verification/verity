module

public import verity.Dataflow
public import verity.protocols.Message

@[expose] public section

set_option autoImplicit false
namespace Rounds
open Verity
universe u
abbrev Party := String
abbrev Inputs := Party → Type → Type

/-- A construction declares the private inputs it uses. A request of type
    I p α can be answered by party p with a value of type α. -/
inductive PrivateInput (I : Inputs) (p : Party) : Type → Type 1 where
  | none : PrivateInput I p Unit
  | ask {α} (request : I p α) : PrivateInput I p α
  /-- Inactive rounds can supply padding without querying the provider.
      An unavailable answer to an active request still aborts. -/
  | whenActive {α} (request : I p α) (active : List Message → Bool) :
      PrivateInput I p (Option α)

/-- The first dependency fixes the statement. A malformed statement fails
    before the check runs. The remaining messages are local to the check. -/
def onStatement {S : Type} (select : Message → Option S)
    (check : S → List Message → Bool) : List Message → Bool
  | d :: xs => (select d).any fun s => check s xs
  | [] => false

variable {I : Inputs} {X : Type} {n : Nat}

/-- An operation run by one party. The party receives its arguments,
    can request a private input, and returns a message or aborts. -/
structure Action (I : Inputs) (n : Nat) where
  party : Party
  {α : Type}
  privateInput : PrivateInput I party α
  function : α → List Message → Option Message

/-- Pure local work on earlier messages. Each output is a wire,
    so consumers can read one result without receiving the rest. -/
abbrev WireFn (n : Nat) (k : Type) := (Fin n → Message) → Thunk (k → Message)

/-- A Dataflow program with `n` message inputs and one result.
    `I` specifies the private inputs each party can request. -/
abbrev Protocol (I : Inputs) (n : Nat) := Dataflow (Instruction (Action I) WireFn) (Fin n) Unit

def Action.ofFn (p : Party) (input : PrivateInput I p X)
    (f : X → (Fin n → Message) → Option Message) : Action I n :=
  ⟨p,input,fun x xs =>
    if h : xs.length = n then f x fun i => xs[i.val]'(by omega) else none⟩

def Action.source (p : Party) (request : I p X) (f : X → Message) : Action I 0 :=
  ⟨p,.ask request,fun x _ => some (f x)⟩

def Action.challenge (v : Party) (slot : I v Message × Nat) : Action I 1 :=
  ⟨v,.ask slot.1,fun bits _ => if bits.length = slot.2 then some bits else none⟩

def Action.reply (p : Party) (request : I p X)
    (f : X → Message → Option Message) : Action I 1 :=
  .ofFn p (.ask request) fun x xs => f x (xs 0)

def Action.reply₂ (p : Party) (request : I p X)
    (f : X → Message → Message → Option Message) : Action I 2 :=
  .ofFn p (.ask request) fun x xs => f x (xs 0) (xs 1)

def Action.test (v : Party) (f : List Message → Bool) : Action I n :=
  ⟨v,.none,fun _ xs => some [f xs]⟩

end Rounds

namespace Rounds
open Verity
variable {I : Inputs} {p v : Party} {n s : Nat} {X J : Type}

/-- A two-party operation. A reply carries the annotation chosen by its
    author. A fixed schedule specializes that annotation to a bit width. -/
inductive Move (I : Inputs) (p v : Party) (R : Type) (n : Nat) where
  | reply {α : Type} (label : R) (request : I p α)
      (f : α → (Fin n → Message) → Option Message)
  | challenge (slot : I v Message × Nat)
  | compute (f : (Fin n → Message) → Message)

def Move.sized (width : Nat) (m : Message) : Option Message :=
  if m.length = width then some m else none

/-- A two-party protocol with replayable control flow. Public computations
    use only messages already fixed in the inner interaction. -/
abbrev Interaction (I : Inputs) (p v : Party) (X Y : Type) (R : Type := Nat) :=
  Dataflow (Instruction (Move I p v R) WireFn) X Y

/-- The live protocol sends each reply in its native format. A reply
    label identifies its use by a later transformation. -/
def Move.native {R : Type} : Move I p v R n → Action I n
  | .reply _ req f => .ofFn p (.ask req) f
  | .challenge (req,w) => ⟨v,.ask req,fun r _ => sized w r⟩
  | .compute f => .ofFn v .none fun _ args => some (f args)

/-- Enforce exact lengths at the boundary to a fixed schedule. -/
def Move.action : Move I p v Nat n → Action I n
  | .reply w req f => .ofFn p (.ask req) fun x args => (f x args).bind (sized w)
  | op => op.native

/-- Change the private input vocabulary and assign each reply its public
    width. Neither choice depends on how many wires an operation reads. -/
def Move.layout {R : Type} {J : Inputs} (includeReq : ∀ {q α}, I q α → J q α)
    (width : R → Nat) : Move I p v R n → Move J p v Nat n
  | .reply label req f => .reply (width label) (includeReq req) f
  | .challenge (req,w) => .challenge (includeReq req,w)
  | .compute f => .compute f

namespace Interaction
variable {R : Type} {k : Nat}

/-- Run a conversation and check its result in the original wire format. -/
def live (g : Interaction I p v (Fin n) (Fin k) R) (check : List Message → Bool) : Protocol I n :=
  Dataflow.comp (.atom (.action (.test v check))) (g.mapActions Move.native)

/-- The same check on the same wires, for replay with a fixed layout. -/
def fixed {J : Inputs} (g : Interaction I p v (Fin n) (Fin k) R) (check : List Message → Bool)
    (includeReq : ∀ {q α}, I q α → J q α) (width : R → Nat) : Interaction J p v (Fin n) Unit :=
  Dataflow.comp (.atom (.action (.compute fun xs => [check (List.ofFn xs)])))
    (g.mapActions (Move.layout includeReq width))

end Interaction

/-- Give each operation a two-party implementation. The rule chooses
    the boundary, including which earlier wires must precede a challenge. -/
def interact.{u} {Op : Nat → Type u} {Y : Type}
    (rule : ∀ {k}, Op k → Interaction I p v (Fin k) Unit)
    (g : Dataflow (Instruction Op WireFn) X Y) : Interaction I p v X Y :=
  Dataflow.expand (Dataflow.implement rule) g

/-- A simple implementation rule for a challenged computation on earlier
    inner wires. The prover must be available to send the response. The
    inner verifier can recompute it. A wrong width sends padding and fails
    the comparison. A mismatch produces an invalid selector
    so replay rejects even when nobody uses the useful output. Only replies
    are committed by concealment. Private operands must arrive by earlier
    replies if they need to be bound before the challenge. -/
def Interaction.challenged (challenge : I v Message × Nat) (send : I p Unit)
    (width : Nat) (f : Message → (Fin n → Message) → Message × Message) :
    Interaction I p v (Fin n) Unit :=
  .letOp (.action (.challenge challenge)) id <|
  .letOp (.compute (K := Bool) (n := n+1) (fun args =>
    let pair := f (args 0) (fun i => args i.succ)
    .pure fun response => if response then pair.2 else pair.1))
    (Fin.cases (.inr ()) Sum.inl) <|
  .letOp (.action (n := 1) (.reply width send fun _ args =>
    some (if (args 0).length = width then args 0 else List.replicate width false))) (fun _ => .inr true) <|
  .letOp (.action (n := 2) (.compute fun args => if args 0 == args 1 then [true] else []))
    #v[Sum.inl (.inr true),.inr ()].get <|
  .cond (k := 0) (.inr ()) (.ret Fin.elim0) (.ret Fin.elim0)
    (.ret fun _ => .inl (.inl (.inl (.inr false))))

namespace Move

/-- One validity bit for the loop and one enable bit per item. A malformed
    validity bit disables both branches, including at capacity zero. -/
def controls (capacity : Nat) (size : Option Nat) : Option (Fin capacity) → Message
  | none => if size.any (· ≤ capacity) then [true] else []
  | some i => [decide (i.val < size.getD 0)]

/-- Only active iterations request private inputs. Inactive iterations
    preserve the carry and return the supplied neutral item. -/
def enabled (capacity : Nat) (use : Option (Fin capacity) → X)
    (initial : Fin s → X) (items : Fin capacity → J → X)
    (body : Fin capacity → Interaction I p v (Fin s ⊕ J) (Fin (s+1)))
    (idle : Message) : Interaction I p v X (Fin (s+capacity)) :=
  let empty : Interaction I p v (Fin s ⊕ (Unit ⊕ J)) (Fin (s+1)) :=
    .letOp (.action (n := 0) (.compute fun _ => idle)) Fin.elim0 <|
      .ret (Fin.addCases (fun i => .inl (.inl i)) (fun _ => .inr ()))
  let step := fun i : Fin capacity =>
    let active := (body i).rewire (Sum.map id Sum.inr)
    Dataflow.cond (.inr (.inl ())) active empty
      (.ret (O := Fin s ⊕ Unit) fun y => .inr (Sum.elim Fin.castSucc (fun _ => Fin.last s) y))
  let input := Sum.elim initial (fun (i,j) => Sum.elim (fun _ => use (some i)) (items i) j)
  let loop := (Dataflow.ret (Fin.addCases Sum.inl (fun i => .inr (i,())))).comp
    ((Dataflow.scan step).rewire input)
  .cond (use none) loop (.ret fun _ => use none) (.ret Sum.inr)

/-- Compute the active count once, before entering the scan. -/
def scan {k : Nat} (capacity : Nat) (source : Fin k → X) (count : (Fin k → Message) → Option Nat)
    (initial : Fin s → X) (items : Fin capacity → J → X)
    (body : Fin capacity → Interaction I p v (Fin s ⊕ J) (Fin (s+1)))
    (idle : Message) : Interaction I p v X (Fin (s+capacity)) :=
  .letOp (.compute (fun x => Thunk.pure (controls capacity (count x)))) source <|
    enabled capacity Sum.inr (Sum.inl ∘ initial) (fun i => Sum.inl ∘ items i) body idle

/-- Project the control bits and all item wires from the same list.
    Repeated items keep their positions. An empty list differs from refusal. -/
def inputs (capacity : Nat) (xs : Option (List Message)) :
    Thunk (Option (Fin capacity) ⊕ Fin capacity → Message) :=
  let items := (xs.getD []).toArray
  .pure <| Sum.elim (controls capacity (xs.map List.length)) fun i => items[i.val]?.getD []

/-- Prepare the items once. Each body sees only its own input. -/
def map {k : Nat} (capacity : Nat) (source : Fin k → X)
    (prepare : (Fin k → Message) → Option (List Message))
    (body : Fin capacity → Interaction I p v (Fin 1) (Fin 1))
    (idle : Message) : Interaction I p v X (Fin capacity) :=
  .letOp (.compute (fun x => inputs capacity (prepare x))) source <|
    (Dataflow.ret fun i => Fin.natAdd 0 i).comp
      (enabled capacity (Sum.inr ∘ Sum.inl) (s := 0) Fin.elim0
      (fun i _ => .inr (.inr i)) (fun i => (body i).rewire Sum.inr) idle)

end Move
end Rounds
