module

public import verity.Dataflow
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

/-- Public-coin protocols restrict who can supply a value and distinguish
    challenges from replies. Only recursion needs a width for each reply. -/
inductive Boundary where
  | any
  | publicCoin (p v : Party) (label : Type := Nat)

/-- One vocabulary for protocol graphs. An unrestricted operation can
    request a private input at its location. On a public-coin boundary
    every private input must be a prover reply or a verifier challenge.
    The verifier can also compute a function of public wires. -/
inductive Protocol.Op (I : Inputs) : Boundary → Nat → Type 1 where
  | atParty {α : Type} {n : Nat} (party : Party) (input : PrivateInput I party α)
      (f : α → List Message → Option Message) : Op I .any n
  | reply {p v : Party} {R α : Type} {n : Nat} (label : R) (request : I p α)
      (f : α → (Fin n → Message) → Option Message) : Op I (.publicCoin p v R) n
  | challenge {p v : Party} {R : Type} {n : Nat} (slot : I v Message × Nat) :
      Op I (.publicCoin p v R) n
  | compute {p v : Party} {R : Type} {n : Nat} (f : (Fin n → Message) → Message) :
      Op I (.publicCoin p v R) n

abbrev WireFn (n : Nat) (k : Type) := (Fin n → Message) → Thunk (k → Message)

/-- Message wires, ordered like every other Dataflow graph. -/
abbrev Protocol (I : Inputs) (X Y : Type) (b : Boundary := .any) :=
  Dataflow (Instruction (Protocol.Op I b) WireFn) X Y

namespace Protocol.Op
variable {p v : Party} {R : Type}

/-- The location is determined once, also for a challenge independent of its inputs. -/
def party {b : Boundary} : Op I b n → Party
  | .atParty l .. => l
  | .reply (p := l) .. => l
  | .challenge (v := l) .. | .compute (v := l) .. => l

@[simp] theorem party_atParty (l : Party) (x : PrivateInput I l X)
    (f : X → List Message → Option Message) :
    (atParty (n := n) l x f).party = l := rfl

def ofFn (p : Party) (input : PrivateInput I p X)
    (f : X → (Fin n → Message) → Option Message) : Op I .any n :=
  .atParty p input fun x xs =>
    if h : xs.length = n then f x fun i => xs[i.val]'(by omega) else none

def source (p : Party) (request : I p X) (f : X → Message) : Op I .any 0 :=
  .atParty p (.ask request) fun x _ => some (f x)

def issue (v : Party) (slot : I v Message × Nat) : Op I .any n :=
  .atParty v (.ask slot.1) fun bits _ => Message.sized slot.2 bits

def read (p : Party) (request : I p X)
    (f : X → Message → Option Message) : Op I .any 1 :=
  .ofFn p (.ask request) fun x xs => f x (xs 0)

def read₂ (p : Party) (request : I p X)
    (f : X → Message → Message → Option Message) : Op I .any 2 :=
  .ofFn p (.ask request) fun x xs => f x (xs 0) (xs 1)

def test (v : Party) (f : List Message → Bool) : Op I .any n :=
  .atParty v .none fun _ xs => some [f xs]

/-- Interpret a reply label at the output of its producer. -/
def lower (finish : R → Option Message → Option Message) :
    Op I (.publicCoin p v R) n → Op I .any n
  | .reply r req f => .ofFn p (.ask req) fun x args => finish r (f x args)
  | .challenge slot => .issue v slot
  | .compute f => .ofFn v .none fun _ args => some (f args)

def native : Op I (.publicCoin p v R) n → Op I .any n := lower fun _ => id

def layout {J : Inputs} (includeReq : ∀ {q α}, I q α → J q α)
    (width : R → Nat) : Op I (.publicCoin p v R) n → Op J (.publicCoin p v) n
  | .reply label req f => .reply (width label) (includeReq req) f
  | .challenge (req,w) => .challenge (includeReq req,w)
  | .compute f => .compute f

end Protocol.Op

variable {p v : Party} {s : Nat} {J : Type}
namespace Protocol
variable {R : Type} {k : Nat}

/-- Execute the graph with the declared exact reply widths. -/
def direct {Y : Type} (g : Protocol I X Y (.publicCoin p v)) : Protocol I X Y :=
  g.mapActions (Op.lower fun w m => m.bind (Message.sized w))

/-- Run a conversation and check its result in the original wire format. -/
def live (g : Protocol I (Fin n) (Fin k) (.publicCoin p v R)) (check : List Message → Bool) : Protocol I (Fin n) Unit :=
  Dataflow.comp (.atom (.action (.test v check))) (g.mapActions Protocol.Op.native)

/-- The same check on the same wires, for replay with a fixed layout. -/
def fixed (g : Protocol I (Fin n) (Fin k) (.publicCoin p v R)) (check : List Message → Bool)
    (width : R → Nat) : Protocol I (Fin n) Unit (.publicCoin p v) :=
  Dataflow.comp (.atom (.action (.compute fun xs => [check (List.ofFn xs)])))
    (g.mapActions (Protocol.Op.layout (fun q => q) width))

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
    Protocol I (Fin n) Unit (.publicCoin p v) :=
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

namespace Protocol

/-- One validity bit for the loop and one enable bit per item. A malformed
    validity bit disables both branches, including at capacity zero. -/
def controls (capacity : Nat) (size : Option Nat) : Option (Fin capacity) → Message
  | none => if size.any (· ≤ capacity) then [true] else []
  | some i => [decide (i.val < size.getD 0)]

/-- Only active iterations request private inputs. Inactive iterations
    preserve the carry and return the supplied neutral item. -/
def enabled (capacity : Nat) (use : Option (Fin capacity) → X)
    (initial : Fin s → X) (items : Fin capacity → J → X)
    (body : Fin capacity → Protocol I (Fin s ⊕ J) (Fin (s+1)) (.publicCoin p v))
    (idle : Message) : Protocol I X (Fin (s+capacity)) (.publicCoin p v) :=
  let empty : Protocol I (Fin s ⊕ (Unit ⊕ J)) (Fin (s+1)) (.publicCoin p v) :=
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
def scanActive {k : Nat} (capacity : Nat) (source : Fin k → X) (count : (Fin k → Message) → Option Nat)
    (initial : Fin s → X) (items : Fin capacity → J → X)
    (body : Fin capacity → Protocol I (Fin s ⊕ J) (Fin (s+1)) (.publicCoin p v))
    (idle : Message) : Protocol I X (Fin (s+capacity)) (.publicCoin p v) :=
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
    (body : Fin capacity → Protocol I (Fin 1) (Fin 1) (.publicCoin p v))
    (idle : Message) : Protocol I X (Fin capacity) (.publicCoin p v) :=
  .letOp (.compute (fun x => inputs capacity (prepare x))) source <|
    (Dataflow.ret fun i => Fin.natAdd 0 i).comp
      (enabled capacity (Sum.inr ∘ Sum.inl) (s := 0) Fin.elim0
      (fun i _ => .inr (.inr i)) (fun i => (body i).rewire Sum.inr) idle)

end Protocol
end Rounds
