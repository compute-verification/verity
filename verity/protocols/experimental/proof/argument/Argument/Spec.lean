/-
A spec: one run of a protocol written statically, as its parties and its rounds in order. Every protocol is a value of
`Spec`, and a spec imports another by holding runs of it in its order.
-/
module

public import Base.Bytes

@[expose] public section

namespace Core

open Flock (V)

/-- A principal is in no protocol and sends no message. It trusts some parties. -/
inductive Principal where
  | auditor
  | developer
  deriving DecidableEq, Repr

/-- A party runs an algorithm. Any party can deviate. -/
inductive Party where
  | prover
  | verifier
  | attester (name : String)
  deriving DecidableEq, Repr

namespace Party

/-- The principal that trusts the party not to deviate. -/
def trustedBy : Party → Principal
  | .prover => .developer
  | .verifier | .attester _ => .auditor

/-- What a party's functions are given besides what the party holds: the prover its input, of type `W`; an attester
what it observes where it sits; the verifier nothing. -/
def Reads (W : Type) : Party → Type
  | .prover => W
  | .attester _ => ByteArray
  | .verifier => Unit

/-- What a party is given in a run of an imported spec: the prover `f` of its input, and any other party the same. -/
def Reads.map {W W' : Type} (f : W → W') : (p : Party) → p.Reads W → p.Reads W'
  | .prover, input => f input
  | .attester _, observed => observed
  | .verifier, () => ()

/-- What each party is given where the prover's input is `input` and no attester observes anything. -/
def given {W : Type} (input : W) : (p : Party) → p.Reads W
  | .prover => input
  | .attester _ => ByteArray.empty
  | .verifier => ()

end Party

/-- What a party holds of a run, in the run's order: each round's message where the party sent or received it, and the
bit of each run inside it where the party is the verifier. -/
abbrev Held := Array (Option ByteArray)

/-- The verifier's bit. -/
def ACCEPT : ByteArray := ⟨#[1]⟩

def REJECT : ByteArray := ⟨#[0]⟩

/-- **A message**, one kind for every party. `compute` is its sender's function of what the sender is given, what it
holds of the run and `randomness` fresh bytes: it gives the message, or it aborts with its reason. A random string is
a message whose function returns its randomness (`Message.random`). -/
structure Message (W : Type) where
  sender : Party
  receivers : List Party
  /-- Its length, in bytes. -/
  size : Nat
  randomness : Nat := 0
  /-- Ticks on a receiver's clock, after its last timestamp, by which the message reaches it; `none`: no deadline. -/
  deadline : Option Nat := none
  compute : sender.Reads W → Held → (randomness : ByteArray) → V ByteArray

namespace Message

def random {W : Type} (sender : Party) (receivers : List Party) (size : Nat) : Message W :=
  { sender, receivers, size, randomness := size, compute := fun _ _ r => pure r }

/-- The party sends or receives the message. -/
def holds {W : Type} (m : Message W) (p : Party) : Bool := p == m.sender || m.receivers.contains p

end Message

/-- **A spec's order**: its rounds, and the runs of the specs it imports, with `W` the type of the prover's input. -/
inductive Order : Type → Type 1 where
  /-- A round: one message. The order after it reads the message where every party of the run holds it. -/
  | round {W : Type} (message : Message W) (next : Option ByteArray → Order W) : Order W
  /-- A run of an imported spec, whose order is `inner`, among `parties`, where its prover's input is `input` of this
  one's. Its bit is the verifier's to hold, and no other party's. -/
  | run {W W' : Type} (input : W → W') (parties : List Party) (inner : Order W') (next : Order W) : Order W
  /-- The last round, the verifier's. Its message is the run's bit: accept where `check` accepts what the verifier
  holds, and else `check`'s refusal by name. -/
  | last {W : Type} (check : Held → V Unit) : Order W

/-- **A spec**: one run of a protocol. It declares three types, its parameters, its statement and the prover's input,
and its order is a function of the first two. -/
structure Spec where
  /-- Its id and version. -/
  id : String
  /-- Its own parameters. -/
  Params : Type
  Statement : Type
  Input : Type
  parties : List Party
  order : Params → Statement → Order Input

/-- **A run of `S`** in the order of a spec that imports it: at the parameters `pp`, on the statement `x`, where
`input` gives `S`'s prover its input from the importing spec's. -/
def Spec.run (S : Spec) (pp : S.Params) (x : S.Statement) {W : Type} (input : W → S.Input) (next : Order W) :
    Order W :=
  .run input S.parties (S.order pp x) next

namespace Specs

/-- The parameters of a list of specs: each entry's own. -/
def Params : List Spec → Type
  | [] => Unit
  | S :: rest => S.Params × Params rest

def Statement : List Spec → Type
  | [] => Unit
  | S :: rest => S.Statement × Statement rest

def Input : List Spec → Type
  | [] => Unit
  | S :: rest => S.Input × Input rest

/-- One run of each spec, in order, and then `next`. -/
def runs :
    (specs : List Spec) → Params specs → Statement specs → {W : Type} → (W → Input specs) → Order W → Order W
  | [], _, _, _, _, next => next
  | S :: rest, (pp, pps), (x, xs), _, input, next =>
    S.run pp x (fun w => (input w).1) (runs rest pps xs (fun w => (input w).2) next)

end Specs

def LIST : String := "list: an entry's run is rejected"

/-- **The list**: a spec that imports each entry. Its order is one run of each, on the statement the list's statement
has for it, and then its one round: the verifier accepts where every entry's run ended with accept. An entry gives
the list one bit, and reads no message of another entry. -/
def Spec.list (specs : List Spec) : Spec where
  id := s!"[{", ".intercalate (specs.map (·.id))}]"
  Params := Specs.Params specs
  Statement := Specs.Statement specs
  Input := Specs.Input specs
  parties := (.verifier :: specs.flatMap (·.parties)).eraseDups
  order pp x :=
    Specs.runs specs pp x (fun input => input)
      (.last fun held => if held.all (· == some ACCEPT) then pure () else throw LIST)

end Core
