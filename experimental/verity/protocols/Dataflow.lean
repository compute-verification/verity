module

public import verity.Instruction
public import verity.protocols.Message

@[expose] public section

set_option autoImplicit false
namespace Rounds
open Verity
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

def Message.sized (width : Nat) (m : Message) : Option Message :=
  if m.length = width then some m else none

/-- A local function can ask for a typed input at its location. -/
structure Local (I : Inputs) (n : Nat) where
  atParty ::
  party : Party
  {α : Type}
  input : PrivateInput I party α
  apply : α → List Message → Option Message

abbrev WireFn (n : Nat) (k : Type) := (Fin n → Message) → Thunk (k → Message)

/-- A pure expression that returns one wire. -/
def WireFn.single (f : (Fin n → Message) → Message) : WireFn n Unit := fun x =>
  let y := f x
  .pure fun _ => y

/-- A graph on message wires. The operation vocabulary is an ordinary
    parameter, just as it is for Dataflow. -/
abbrev Protocol.{u} (A : Nat → Type u) (X Y : Type) :=
  Dataflow.Program (Instruction A WireFn) Empty X Y

namespace Local

def ofFn (p : Party) (input : PrivateInput I p X)
    (f : X → (Fin n → Message) → Option Message) : Local I n :=
  .atParty p input fun x xs =>
    if h : xs.length = n then f x fun i => xs[i.val]'(by omega) else none

def source (p : Party) (request : I p X) (f : X → Message) : Local I 0 :=
  .atParty p (.ask request) fun x _ => some (f x)

def issue (v : Party) (slot : I v Message × Nat) : Local I n :=
  .atParty v (.ask slot.1) fun bits _ => Message.sized slot.2 bits

def read (p : Party) (request : I p X)
    (f : X → Message → Option Message) : Local I 1 :=
  .ofFn p (.ask request) fun x xs => f x (xs 0)

def read₂ (p : Party) (request : I p X)
    (f : X → Message → Message → Option Message) : Local I 2 :=
  .ofFn p (.ask request) fun x xs => f x (xs 0) (xs 1)

def test (v : Party) (f : List Message → Bool) : Local I n :=
  .atParty v .none fun _ xs => some [f xs]

end Local

/-- One sender per message. In the graph, a function sees its arguments.
    After scheduling it reads the transcript prefix and has an activation
    condition. Neither representation places a distribution on inputs. -/
inductive Normalized.Slot (I : Inputs) (p v : Party) (R : Type := Nat)
    (Args : Type := List Message) (Guard : Type := List Message → Bool) where
  | reply {α : Type} (label : R) (request : I p α) (active : Guard)
      (f : α → Args → Option Message)
  | challenge (slot : I v Message × Nat) (active : Guard)

/-- Branches in the graph already determine when a send runs. -/
abbrev Send (I : Inputs) (p v : Party) (R : Type := Nat) (n : Nat) :=
  Normalized.Slot I p v R (Fin n → Message) Unit

namespace Send
variable {p v : Party} {R : Type}

def prover (label : R) (req : I p X)
    (f : X → (Fin n → Message) → Option Message) : Send I p v R n :=
  .reply label req () f

def verifier (slot : I v Message × Nat) : Send I p v R n :=
  .challenge slot ()

def party : Send I p v R n → Party
  | .reply .. => p
  | .challenge .. => v

/-- Interpret a reply label at the output of its producer. -/
def lower (finish : R → Option Message → Option Message) :
    Send I p v R n → Local I n
  | .reply r req _ f => .ofFn p (.ask req) fun x args => finish r (f x args)
  | .challenge slot _ => .issue v slot

def native : Send I p v R n → Local I n := lower fun _ => id

def layout {J : Inputs} (includeReq : ∀ {q α}, I q α → J q α)
    (width : R → Nat) : Send I p v R n → Send J p v Nat n
  | .reply label req _ f => .prover (width label) (includeReq req) f
  | .challenge (req,w) _ => .verifier (includeReq req,w)

end Send

variable {p v : Party} {s : Nat} {J : Type}
namespace Protocol
variable {R : Type} {k : Nat}

/-- Execute the graph with the declared exact reply widths. -/
def direct {Y : Type} (g : Protocol (Send I p v) X Y) : Protocol (Local I) X Y :=
  g.mapActions (Send.lower fun w m => m.bind (Message.sized w))

/-- Run a conversation and check its result in the original wire format. -/
def live (g : Protocol (Send I p v R) (Fin n) (Fin k)) (check : List Message → Bool) :
    Protocol (Local I) (Fin n) Unit :=
  Dataflow.Program.comp (.prim (.action (.test v check))) (g.mapActions Send.native)

/-- The same check on the same wires, for replay with a fixed layout. -/
def fixed (g : Protocol (Send I p v R) (Fin n) (Fin k)) (check : List Message → Bool)
    (width : R → Nat) : Protocol (Send I p v) (Fin n) Unit :=
  Dataflow.Program.comp (.prim (.compute (WireFn.single fun xs => [check (List.ofFn xs)])))
    (g.mapActions (Send.layout (fun q => q) width))

end Protocol

/-- A simple implementation rule for a challenged computation on earlier
    inner wires. The prover must be available to send the response. The
    inner verifier can recompute it. A wrong width sends padding and fails
    the comparison. A mismatch produces an invalid selector
    so replay rejects even when nobody uses the useful output. Only replies
    are committed by concealment. Private operands must arrive by earlier
    replies if they need to be bound before the challenge. -/
def Protocol.challenged (challenge : I v Message × Nat) (send : I p Unit)
    (width : Nat) (f : Message → (Fin n → Message) → Message × Message) :
    Protocol (Send I p v) (Fin n) Unit :=
  .letOp (.action (.verifier challenge)) id <|
  .letOp (.compute (K := Bool) (n := n+1) (fun args =>
    let pair := f (args 0) (fun i => args i.succ)
    .pure fun response => if response then pair.2 else pair.1))
    (Fin.cases (.inr ()) Sum.inl) <|
  .letOp (.action (n := 1) (.prover width send fun _ args =>
    some (if (args 0).length = width then args 0 else List.replicate width false))) (fun _ => .inr true) <|
  .letOp (.compute (n := 2) (WireFn.single fun args => if args 0 == args 1 then [true] else []))
    #v[Sum.inl (.inr true),.inr ()].get <|
  .cond (K := Fin 0) (.inr ()) (.ret Fin.elim0) (.ret Fin.elim0)
    (.ret fun _ => .inl (.inl (.inl (.inr false))))

namespace Protocol

/-- One validity bit for the loop and one enable bit per item. A malformed
    validity bit disables both branches, including at capacity zero. -/
def controls (capacity : Nat) (size : Option Nat) : Option (Fin capacity) → Message
  | none => if size.any (· ≤ capacity) then [true] else []
  | some i => [decide (i.val < size.getD 0)]

universe u
variable {A : Nat → Type u}

/-- Only active iterations request private inputs. Inactive iterations
    preserve the carry and return the supplied neutral item. -/
def enabled (capacity : Nat) (use : Option (Fin capacity) → X)
    (initial : Fin s → X) (items : Fin capacity → J → X)
    (body : Fin capacity → Protocol A (Fin s ⊕ J) (Fin (s+1)))
    (idle : Message) : Protocol A X (Fin (s+capacity)) :=
  let empty : Protocol A (Fin s ⊕ (Unit ⊕ J)) (Fin (s+1)) :=
    .letOp (.compute (n := 0) (WireFn.single fun _ => idle)) Fin.elim0 <|
      .ret (Fin.addCases (fun i => .inl (.inl i)) (fun _ => .inr ()))
  let step := fun i : Fin capacity =>
    let active := (body i).rewire (Sum.map id Sum.inr)
    Dataflow.Program.cond (.inr (.inl ())) active empty
      (.ret (O := Fin s ⊕ Unit) fun y => .inr (Sum.elim Fin.castSucc (fun _ => Fin.last s) y))
  let input := Sum.elim initial (fun (i,j) => Sum.elim (fun _ => use (some i)) (items i) j)
  let loop := (Dataflow.Program.ret (Fin.addCases Sum.inl (fun i => .inr (i,())))).comp
    ((Dataflow.Program.scanIndexed step).rewire input)
  .cond (use none) loop (.ret fun _ => use none) (.ret Sum.inr)

/-- Compute the active count once, before entering the scan. -/
def scanActive {k : Nat} (capacity : Nat) (source : Fin k → X) (count : (Fin k → Message) → Option Nat)
    (initial : Fin s → X) (items : Fin capacity → J → X)
    (body : Fin capacity → Protocol A (Fin s ⊕ J) (Fin (s+1)))
    (idle : Message) : Protocol A X (Fin (s+capacity)) :=
  .letOp (.compute (fun x => Thunk.pure (controls capacity (count x)))) source <|
    enabled capacity Sum.inr (Sum.inl ∘ initial) (fun i => Sum.inl ∘ items i) body idle

/-- Project the control bits and all item wires from the same list.
    Repeated items keep their positions. An empty list differs from refusal. -/
def inputs (capacity : Nat) (xs : Option (List Message)) :
    Thunk (Option (Fin capacity) ⊕ Fin capacity → Message) :=
  let items := (xs.getD []).toArray
  .pure <| Sum.elim (controls capacity (xs.map List.length)) fun i => items[i.val]?.getD []

/-- Prepare the items once. Each body sees only its own input. -/
def mapActive {k : Nat} (capacity : Nat) (source : Fin k → X)
    (prepare : (Fin k → Message) → Option (List Message))
    (body : Fin capacity → Protocol A (Fin 1) (Fin 1))
    (idle : Message) : Protocol A X (Fin capacity) :=
  .letOp (.compute (fun x => inputs capacity (prepare x))) source <|
    (Dataflow.Program.ret fun i => Fin.natAdd 0 i).comp
      (enabled capacity (Sum.inr ∘ Sum.inl) (s := 0) Fin.elim0
      (fun i _ => .inr (.inr i)) (fun i => (body i).rewire Sum.inr) idle)

end Protocol
end Rounds
