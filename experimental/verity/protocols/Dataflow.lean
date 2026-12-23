import verity.Dataflow
import verity.protocols.Round

set_option autoImplicit false
namespace Rounds
open Verity
universe u
variable {I : Inputs} {X : Type} {n : Nat}

/-- A round before wiring. The local computation cannot inspect the
    addresses chosen by its parent. -/
structure Action (I : Inputs) (n : Nat) where
  party : Party
  {α : Type}
  privateInput : PrivateInput I party α
  function : α → List Message → Option Message

/-- Pure local work on earlier messages. Each output is a wire,
    so consumers can read one result without receiving the rest. -/
abbrev WireFn (n : Nat) (k : Type) := (Fin n → Message) → Thunk (k → Message)

/-- In a protocol graph the inputs are numbered locally. There is one result,
    which the parent can use without naming any of the child's rounds. -/
abbrev Graph (I : Inputs) (n : Nat) := Dataflow (Action I) WireFn (Fin n) Unit

def Action.wire (a : Action I n) (args : Fin n → Nat) : Round I :=
  ⟨a.party, List.ofFn args, a.privateInput, a.function, false⟩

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

def reply (p : Party) (request : I p X) (fromId : Nat)
    (f : X → Message → Option Message) : Round I :=
  (Action.reply p request f).wire fun _ => fromId

end Rounds

namespace Verity.Dataflow
universe u
variable {Op : Nat → Type u} {W : Nat → Type → Type} {X Y : Type}

/-- Materialize the copies only when a consumer needs a flat list of rounds. -/
def unrollLoop {S X Y : Type} :
    {n : Nat} → (Fin n → Dataflow Op W (S ⊕ X) (S ⊕ Y)) → Dataflow Op W (Batch S n X) (Batch S n Y)
  | 0, _ => .ret (Sum.elim Sum.inl fun z => Fin.elim0 z.1)
  | n+1, p =>
    let first : Dataflow Op W (Batch S (n+1) X) (S ⊕ Y) :=
      (p 0).rewire (Sum.map id (fun x => (0,x)))
    let tail := (unrollLoop (fun i => p i.succ)).rewire (J := Batch S (n+1) X ⊕ (S ⊕ Y))
      (Sum.elim (fun s => .inr (.inl s)) (fun (i,x) => .inl (.inr (i.succ,x))))
    first.plug (tail.plug (.ret (Sum.elim (fun s => .inr (.inl s)) fun (i,y) =>
      Fin.cases (.inl (.inr (.inr y))) (fun j => .inr (.inr (j,y))) i)))

def unrollLoops {X Y : Type} (p : Dataflow Op W X Y) : Dataflow Op W X Y :=
  match p with
  | .ret refs => .ret refs
  | .apply op args rest => .apply op args rest.unrollLoops
  | .letMany f args rest => .letMany f args rest.unrollLoops
  | .cond b t e rest => .cond b t.unrollLoops e.unrollLoops rest.unrollLoops
  | .loop body args rest =>
    ((unrollLoop fun i => (body i).unrollLoops).rewire args).plug rest.unrollLoops

end Verity.Dataflow

namespace Rounds
open Verity
universe u
variable {I : Inputs} {X Y : Type} {Op : Nat → Type u} {W : Nat → Type → Type}

/-- Emit a straight-line fragment. next is the first new message index.
    Results preserve order and aliases, even when a child returns one of
    its inputs. Normalize choices and local bindings before lowering. -/
def scheduleFlat {X Y : Type} (p : Dataflow Op W X Y) (wire : ∀ {k}, Op k → (Fin k → Nat) → Round I)
    (next : Nat) (inputs : X → Fin next) : Option (Protocol I × (Y → Nat)) :=
  match p with
  | .ret refs => some ([], Fin.val ∘ inputs ∘ refs)
  | .apply op args rest => do
    let scope := Sum.elim (Fin.castSucc ∘ inputs) (fun _ : Unit => Fin.last next)
    let (g, outputs) ← scheduleFlat rest wire (next+1) scope
    return (wire op (Fin.val ∘ inputs ∘ args) :: g, outputs)
  | .letMany .. | .cond .. | .loop .. => none

def schedule (p : Dataflow Op W X Y) (action : ∀ {k}, Op k → Action I k)
    (next : Nat) (inputs : X → Fin next) : Option (Protocol I × (Y → Nat)) :=
  scheduleFlat p.unrollLoops (fun op => (action op).wire) next inputs

end Rounds

namespace Rounds
open Verity
variable {I : Inputs} {p v : Party} {n s : Nat} {X J : Type}

/-- Interpret the operations of an ordinary dataflow graph at the
    two-party boundary. Widths are in bits. -/
inductive Move (I : Inputs) (p v : Party) (n : Nat) where
  | reply {α : Type} (width : Nat) (request : I p α)
      (f : α → (Fin n → Message) → Option Message)
  | challenge (slot : I v Message × Nat)
  | compute (f : (Fin n → Message) → Message)

def Move.sized (width : Nat) (m : Message) : Option Message :=
  if m.length = width then some m else none

/-- Ordinary selected-arm execution, before reserving any messages. -/
def Move.action : Move I p v n → Action I n
  | .reply w req f => .ofFn p (.ask req) fun x args => (f x args).bind (sized w)
  | .challenge (req,w) => ⟨v,.ask req,fun r _ => sized w r⟩
  | .compute f => .ofFn v .none fun _ args => some (f args)

/-- A two-party protocol with replayable control flow. Public computations
    use only messages already fixed in the inner interaction. -/
abbrev Interaction (I : Inputs) (p v : Party) := Dataflow (Move I p v) WireFn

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
    .apply (n := 0) (.compute fun _ => idle) Fin.elim0 <|
      .ret (Fin.addCases (fun i => .inl (.inl i)) (fun _ => .inr ()))
  let step := fun i : Fin capacity =>
    let active := (body i).rewire (Sum.map id Sum.inr)
    Dataflow.cond (.inr (.inl ())) active empty
      (.ret (O := Fin s ⊕ Unit) fun y => .inr (Sum.elim Fin.castSucc (fun _ => Fin.last s) y))
  let input := Sum.elim initial (fun (i,j) => Sum.elim (fun _ => use (some i)) (items i) j)
  let loop := ((Dataflow.scanIndexed step).rewire input).plug
    (.ret (Fin.addCases (fun i => .inr (.inl i)) (fun i => .inr (.inr (i,())))))
  .cond (use none) loop (.ret fun _ => use none) (.ret Sum.inr)

/-- Compute the active count once, before entering the scan. -/
def scan {k : Nat} (capacity : Nat) (source : Fin k → X) (count : (Fin k → Message) → Option Nat)
    (initial : Fin s → X) (items : Fin capacity → J → X)
    (body : Fin capacity → Interaction I p v (Fin s ⊕ J) (Fin (s+1)))
    (idle : Message) : Interaction I p v X (Fin (s+capacity)) :=
  .letMany (fun x => Thunk.pure (controls capacity (count x))) source <|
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
  .letMany (fun x => inputs capacity (prepare x)) source <|
    (enabled capacity (Sum.inr ∘ Sum.inl) (s := 0) Fin.elim0
      (fun i _ => .inr (.inr i)) (fun i => (body i).rewire Sum.inr) idle).plug
        (.ret fun i => .inr (Fin.natAdd 0 i))

end Move
end Rounds
