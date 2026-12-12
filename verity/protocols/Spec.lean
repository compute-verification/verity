module

public import Base.Bytes

/-!
A spec: one run of a protocol written statically, as its parties and its rounds in order. Every protocol is a value of
`Spec`, and a spec imports another by holding runs of it in its order.
-/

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

/-- A message a party holds, with its own clock's reading when it sent or received it. Every time of a spec is in
the clock's unit, which on a device is the nanosecond. -/
structure Stamped where
  bytes : ByteArray
  time : Nat

/-- The verifier's bit. -/
def ACCEPT : ByteArray := ⟨#[1]⟩

def REJECT : ByteArray := ⟨#[0]⟩

/-- What a party holds of a run, in the run's order: each round's message where the party sent or received it, and the
bit of each run inside it where the party is the verifier. -/
abbrev Held := Array (Option Stamped)

namespace Held

/-- Entry `i`'s bytes, empty where the party holds none. -/
def bytes (held : Held) (i : Nat) : ByteArray := (held[i]?.join.map (·.bytes)).getD .empty

/-- The party's last timestamp in the run. -/
def last (held : Held) : Option Nat := held.findSomeRev? fun e => e.map (·.time)

/-- The party's timestamp that a message's times count from: of the entry at `since`, or its last. -/
def base (held : Held) : (since : Option Nat) → Option Nat
  | some place => held[place]?.join.map (·.time)
  | none => held.last

/-- Every entry is a run's bit, and it is accept. -/
def accepts (held : Held) : Bool := held.all fun e => e.map (·.bytes) == some ACCEPT

end Held

/-- What a party's function reads. Its device gives it the last three. -/
structure View (Given : Type) where
  given : Given
  /-- What the party holds of the run so far. -/
  held : Held
  /-- Fresh bytes, as many as the message's `randomness`. -/
  randomness : ByteArray
  /-- Its clock's reading. -/
  now : Nat
  /-- What its device stores under the spec's id. -/
  kept : Option ByteArray

/-- **A message**, one kind for every party. `compute` is its sender's function: it gives the message, or it aborts
with its reason. A random string is a message whose function returns its randomness (`Message.random`). -/
structure Message (W : Type) where
  sender : Party
  receivers : List Party
  /-- Its length, in bytes. -/
  size : Nat
  /-- Where false, `size` is the most the message may be, and its length is the sender's to choose. -/
  exact : Bool := true
  randomness : Nat := 0
  /-- How long after a receiver's last timestamp in the run the message may reach it, on that receiver's clock. -/
  deadline : Option Nat := none
  /-- How long after the sender's last timestamp in the run the sender waits before it sends the message, on its own
  clock. No receiver checks it. -/
  earliest : Option Nat := none
  /-- The place of an earlier message of the run: `deadline` and `earliest` count from a party's timestamp of that
  message, where it holds it, in place of its last. -/
  since : Option Nat := none
  /-- A function the sender's device has for the spec, by name: the message is that function of what `compute`
  gives. -/
  program : Option String := none
  /-- The sender's device stores the message under the spec's id, in place of what it stored there. -/
  kept : Bool := false
  compute : View (sender.Reads W) → V ByteArray

namespace Message

def random {W : Type} (sender : Party) (receivers : List Party) (size : Nat) : Message W :=
  { sender, receivers, size, randomness := size, compute := fun view => pure view.randomness }

/-- A message of `n` bytes has the order's length. -/
def fits {W : Type} (m : Message W) (n : Nat) : Bool := if m.exact then n == m.size else n ≤ m.size

/-- The party sends or receives the message. -/
def holds {W : Type} (m : Message W) (p : Party) : Bool := p == m.sender || m.receivers.contains p

/-- The order after the message reads it: every party of the run holds it, and no two receivers can hold different
bytes, which a sender the auditor does not trust could send them. -/
def read {W : Type} (m : Message W) (parties : List Party) : Bool :=
  parties.all m.holds && (m.receivers.length ≤ 1 || m.sender.trustedBy == .auditor)

end Message

/-- **A spec's order**: its rounds, and the runs of the specs it imports, with `W` the type of the prover's input.
Runs that follow one another may interleave, and a round waits for every run before it. -/
inductive Order : Type → Type 1 where
  /-- A round: one message. The order after it reads the message where `Message.read` holds. -/
  | round {W : Type} (message : Message W) (next : Option ByteArray → Order W) : Order W
  /-- A run of the imported spec `id`, whose order is `inner`, among `parties`, where its prover's input is `input` of
  this one's and of what the prover holds of this run when that one starts. Its bit is the verifier's to hold, and no
  other party's. -/
  | run {W W' : Type} (id : String) (input : W → Held → W') (parties : List Party) (inner : Order W')
      (next : Order W) : Order W
  /-- The last round, the verifier's. Its message is the run's bit: accept where `check` accepts, and else `check`'s
  refusal by name. -/
  | last {W : Type} (check : View Unit → V Unit) : Order W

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
  .run S.id (fun w _ => input w) S.parties (S.order pp x) next

/-- **`S` on another statement**, under the id `id`: its order at `x` is `S`'s at the statement `each` gives of `x`.
Where the specs that `S` imports state one value, `S` on the statement that holds the value once states it for each. -/
def Spec.on (S : Spec) (id : String) {X : Type} (each : X → S.Statement) : Spec :=
  { S with id, Statement := X, order := fun pp x => S.order pp (each x) }

/-- **`S` taking its parameters and its statement from others**, under the id `id`: its order at `pp` and `x` is `S`'s
at the parameters and the statement `each` gives of them, and where `each` refuses, the verifier's last round refuses by
that name. Where a statement holds values that `S`'s parameters name, `S` takes them from there. -/
def Spec.taking (S : Spec) (id : String) {P X : Type} (each : P → X → V (S.Params × S.Statement)) : Spec :=
  { S with id, Params := P, Statement := X,
           order := fun pp x => match each pp x with
             | .ok (pp, x) => S.order pp x
             | .error why => .last fun _ => throw why }

/-- `order`, where the last round also holds `extra`: the verifier accepts where its check and `extra` accept. -/
def Order.also {W : Type} (extra : View Unit → V Unit) : Order W → Order W
  | .round message next => .round message fun got => (next got).also extra
  | .run id input parties inner next => .run id input parties inner (next.also extra)
  | .last check => .last fun view => do check view; extra view

/-- **`S` with a last round that also holds `extra`**, a function of its parameters, its statement and what the
verifier holds of the run. -/
def Spec.also (S : Spec) (extra : S.Params → S.Statement → Held → V Unit) : Spec :=
  { S with order := fun pp x => (S.order pp x).also fun view => extra pp x view.held }

namespace Specs

/-- The parameters of a list of specs: each entry's own. -/
def Params : List Spec → Type
  | [] => Unit
  | S :: rest => S.Params × Params rest

def Statements : List Spec → Type
  | [] => Unit
  | S :: rest => S.Statement × Statements rest

def Input : List Spec → Type
  | [] => Unit
  | S :: rest => S.Input × Input rest

/-- One run of each spec, in order, and then `next`. -/
def runs :
    (specs : List Spec) → Params specs → Statements specs → {W : Type} → (W → Input specs) → Order W → Order W
  | [], _, _, _, _, next => next
  | S :: rest, (pp, pps), (x, xs), _, input, next =>
    S.run pp x (fun w => (input w).1) (runs rest pps xs (fun w => (input w).2) next)

/-- `P` of each entry at its parameters, its statement and its place in `runs`, the first's `place`. -/
def All (P : (S : Spec) → S.Params → S.Statement → Nat → Prop) :
    (specs : List Spec) → Params specs → Statements specs → (place : Nat) → Prop
  | [], _, _, _ => True
  | S :: rest, (pp, pps), (x, xs), place => P S pp x place ∧ All P rest pps xs (place + 1)

end Specs

def ALL : String := "all: an entry's run is rejected"

/-- **The list**: a spec that imports each entry. Its order is one run of each, on the statement the list's statement
has for it, and then its one round: the verifier accepts where every entry's run ended with accept. An entry gives
the list one bit, and reads no message of another entry. -/
def Spec.all (specs : List Spec) : Spec where
  id := s!"[{", ".intercalate (specs.map (·.id))}]"
  Params := Specs.Params specs
  Statement := Specs.Statements specs
  Input := Specs.Input specs
  parties := (.verifier :: specs.flatMap (·.parties)).eraseDups
  order pp x :=
    Specs.runs specs pp x (fun input => input)
      (.last fun view => if view.held.accepts then pure () else throw ALL)

/-- **One run of `S` for each member** of `members`, in order, and then `next`. Member `k`'s run is on the statement
`members[k]`, where `input · k` gives `S`'s prover its input from the importing spec's. -/
def Spec.each (S : Spec) (pp : S.Params) (members : List S.Statement) {W : Type} (input : W → Nat → S.Input)
    (next : Order W) : Order W :=
  members.zipIdx.foldr (fun (x, k) rest => S.run pp x (fun w => input w k) rest) next

def FOR_EACH : String := "forEach: a member's run is rejected"

/-- **`S` for each statement of a family**: a spec that imports `S`. Its statement is the family, a statement of `S` for each member,
and its order is one run of `S` for each and then its one round: the verifier accepts where every member's run ended
with accept. A member gives it one bit, and reads no message of another member. -/
def Spec.forEach (S : Spec) : Spec where
  id := s!"forEach({S.id})"
  Params := S.Params
  Statement := List S.Statement
  Input := Nat → S.Input
  parties := (.verifier :: S.parties).eraseDups
  order pp members :=
    S.each pp members (fun input => input) (.last fun view => if view.held.accepts then pure () else throw FOR_EACH)

def ADAPTIVE : String := "adaptive: the run on the statement is rejected"

def UNSTATED : String := "adaptive: the order does not read the statement"

def statementRefusal (why : String) : String := s!"adaptive: the first message is no statement: {why}"

def RELAYED : String := "adaptive: the verifier's relay is not the first message"

/-- **`S` with its statement said in the run**, under `id`: a spec that imports `S`, and whose own statement is empty.
The prover's first message is `S`'s statement, as the bytes that `read` reads and at most `most` of them, and the
prover's input is those bytes and then `S`'s. Where the run has a party besides those two, the verifier then sends
every party the statement: an order reads no message that a prover sends two receivers (`Message.read`). Then there is
one run of `S` on the statement, and the verifier's bit is that run's where its relay is the first message: the
verdict reads the relay from the record, and nothing else ties the two. -/
def Spec.adaptive (S : Spec) (id : String) (most : S.Params → Nat) (read : ByteArray → V S.Statement) : Spec :=
  let parties := (S.parties ++ [Party.prover, .verifier]).eraseDups
  let on (said : Nat) (pp : S.Params) : Option ByteArray → Order (ByteArray × S.Input)
    | none => .last fun _ => throw UNSTATED
    | some bytes =>
      match read bytes with
      | .error why => .last fun _ => throw (statementRefusal why)
      | .ok x =>
        S.run pp x (·.2) <| .last fun view =>
          if said > 1 && view.held.bytes 1 != view.held.bytes 0 then throw RELAYED
          else if Held.accepts (view.held.extract said view.held.size) then pure () else throw ADAPTIVE
  { id
    Params := S.Params
    Statement := Unit
    Input := ByteArray × S.Input
    parties
    order := fun pp _ =>
      .round { sender := .prover, receivers := [.verifier], size := most pp, exact := false,
               compute := fun view => pure view.given.1 }
        fun said =>
      if parties.length ≤ 2 then on 1 pp said
      else
        .round { sender := .verifier, receivers := parties.erase .verifier, size := most pp, exact := false,
                 compute := fun view => pure (view.held.bytes 0) }
          (on 2 pp) }

end Core
