module

public import CoreProtocol.Host

/-!
Recursion over a spec: `Rec(S, Com, Out)`, written once for every spec `S` between a prover and a verifier, every
commitment scheme and every argument system's spec `Out`. The verifier holds no message of `S`'s prover, and each run
ends with one run of `Out`.
-/

@[expose] public section

namespace Core.Rec

open Lean (Json)
open Flock (V)

/-- A commitment scheme, as recursion reads it: a commitment to a message under a salt, which the message and the salt
open, and the messages it commits to nothing, each with its refusal by name. -/
structure Com where
  id : String
  /-- Bytes in a commitment. -/
  size : Nat
  /-- Bytes in a salt. -/
  salt : Nat
  commit : (message salt : ByteArray) → ByteArray
  refusal : ByteArray → Option String := fun _ => none

/-- The messages and salts that open commitments, in the commitments' order. -/
abbrev Openings := List (ByteArray × ByteArray)

/-- What the order under recursion has at a place of the inner order, on the way from the first round to a run's
last. -/
inductive Step where
  /-- A message the order reads. -/
  | read (bytes : ByteArray)
  /-- The commitment to a message of the prover's. -/
  | hidden (commitment : ByteArray)
  /-- A message of the prover's after the verifier's last message: no commitment, and the outer prover's input alone. -/
  | withheld
  /-- A message the order does not read. -/
  | unread
  /-- A run, which the way passes. -/
  | ran
  /-- A run, which the way goes into. -/
  | into

def SHAPE : String := "rec: the inner order has other rounds where the commitments are opened"

def OPENINGS : String := "rec: not one opening for each commitment"

def OPENED : String := "rec: an opening is not of its commitment"

def SIZE : String := "rec: an opened message has not its round's length"

def COINS : String := "rec: the inner verifier sends a message to no one"

def INNER : String := "rec: a run inside is rejected"

def OUTER : String := "rec: the outer proof is rejected"

def PARTIES : String := "rec: the inner spec has a party besides a prover and a verifier"

def LATE : String := "rec: the verifier sends a message or a run starts after a message of the prover's it withheld"

/-- `n` bytes of zeros, built by appending halves, so a long message's zeros cost a few copies. -/
def zeros (n : Nat) : ByteArray :=
  if _ : n = 0 then .empty else
    let half := zeros (n / 2)
    if n % 2 == 1 then (half ++ half).push 0 else half ++ half
termination_by n
decreasing_by omega

#guard (List.range 70).all fun n => zeros n == ⟨Array.replicate n 0⟩

/-- Whether the run's way holds a message of the verifier's or a run inside, where each message is read as zeros of its
length, as the order under recursion reads a committed one. `Order` is inductive, so the walk ends on every order; it
is the rule for a message after the verifier's last message (`under`). A message of the verifier's that flips no coins
counts: its device may compute it from coins it keeps, as a coin tree's openings are. -/
def verifierAhead : {W : Type} → Order W → Bool
  | _, .last _ => false
  | _, .round m next => m.sender == .verifier || verifierAhead (next (some (zeros m.size)))
  | _, .run .. => true

/-- The check of the run that `steps` lead to in the inner order `order`, where the commitments on the way open to the
messages `opened`. -/
def reach : {W : Type} → Order W → List Step → List ByteArray → V (View Unit → V Unit)
  | _, .last check, [], _ => pure check
  | _, .round _ next, .read bytes :: steps, opened => reach (next (some bytes)) steps opened
  | _, .round m next, .hidden _ :: steps, message :: opened =>
    if m.fits message.size then reach (next (some message)) steps opened else throw SIZE
  | _, .round m next, .withheld :: steps, message :: opened =>
    if m.fits message.size then reach (next (some message)) steps opened else throw SIZE
  | _, .round _ next, .unread :: steps, opened => reach (next none) steps opened
  | _, .run _ _ _ _ next, .ran :: steps, opened => reach next steps opened
  | _, .run _ _ _ inner _, .into :: steps, opened => reach inner steps opened
  | _, _, _, _ => throw SHAPE

/-- What the inner verifier holds of the run that `steps` lead to, where the commitments open to `opened`: each
message with no timestamp, and each run inside it as accepted. -/
def heldAt : List Step → List ByteArray → Held → Held
  | [], _, held => held
  | .read bytes :: steps, opened, held => heldAt steps opened (held.push (some ⟨bytes, 0⟩))
  | .hidden _ :: steps, message :: opened, held => heldAt steps opened (held.push (some ⟨message, 0⟩))
  | .hidden _ :: steps, [], held => heldAt steps [] (held.push none)
  | .withheld :: steps, message :: opened, held => heldAt steps opened (held.push (some ⟨message, 0⟩))
  | .withheld :: steps, [], held => heldAt steps [] (held.push none)
  | .unread :: steps, opened, held => heldAt steps opened (held.push none)
  | .ran :: steps, opened, held => heldAt steps opened (held.push (some ⟨ACCEPT, 0⟩))
  | .into :: steps, opened, _ => heldAt steps opened #[]

/-- **What an outer proof proves** of the run that `steps` lead to in the inner order `order`: `openings` open the
commitments on the way, each under a salt of the scheme's length, and give each withheld message, under no salt; each
opened message has its round's length, and the run's check accepts at the messages. The
check is of messages alone: it is given no timestamp, no clock and nothing a device stores, and every run inside the
run as accepted. -/
def holds (C : Com) {W : Type} (order : Order W) (steps : List Step) (openings : Openings) : V Unit := do
  let commitments := steps.filterMap fun
    | .hidden commitment => some (some commitment)
    | .withheld => some none
    | _ => none
  if commitments.length != openings.length then throw OPENINGS
  for (commitment, message, _) in commitments.zip openings do
    if let (some _, some why) := (commitment, C.refusal message) then throw why
  if !(commitments.zip openings).all fun
      | (some commitment, message, salt) => salt.size == C.salt && C.commit message salt == commitment
      | (none, _, salt) => salt.isEmpty then
    throw OPENED
  let opened := openings.map (·.1)
  (← reach order steps opened)
    { given := (), held := heldAt steps opened #[], randomness := .empty, now := 0, kept := none }

/-- What a run of the outer argument system is on: the way to a run's last round, and what `holds` says of openings
there. -/
structure Claim where
  steps : List Step
  holds : Openings → V Unit

/-- What the order under recursion keeps of a run, up to a place. -/
structure Sofar where
  /-- The way from the first round of the outermost run. -/
  steps : Array Step
  /-- For each place of the inner order, the two places that stand for it: where the prover holds what it holds
  there in the inner run, and where the verifier does. -/
  places : Array (Nat × Nat) := #[]
  /-- For each commitment, the places of its message and of its salt; for each withheld message, its place alone. -/
  opens : Array (Nat × Option Nat) := #[]
  /-- Whether a message of the prover's on the way is withheld. -/
  late : Bool := false
  /-- Whether the inner round just before is a committed message of the prover's, whose walk (`verifierAhead`) found
  a message of the verifier's or a run ahead: the walk from the round here is the rest of that one and finds them too. -/
  ahead : Bool := false
  /-- The places of the runs inside. -/
  runs : Array Nat := #[]
  /-- Places so far. -/
  size : Nat := 0

namespace Sofar

/-- The place that stands for the inner place `j` to the prover. -/
def own (s : Sofar) (j : Nat) : Nat := (s.places.getD j (j, j)).1

/-- The place that stands for the inner place `j` to any other party. -/
def wire (s : Sofar) (j : Nat) : Nat := (s.places.getD j (j, j)).2

/-- What party `p` holds of the inner run, from what it holds of the run under recursion. -/
def held (s : Sofar) (p : Party) (held : Held) : Held :=
  s.places.map fun (own, wire) => (held[if p == .prover then own else wire]?).join

/-- The openings of the run's commitments, from what the prover holds. -/
def openings (s : Sofar) (held : Held) : Openings :=
  s.opens.toList.map fun (message, salt) => (held.bytes message, (salt.map held.bytes).getD .empty)

/-- What a function of the inner order reads, from what its party's function reads under recursion. -/
def view (s : Sofar) (p : Party) {W U : Type} (given : U → W) (v : View (p.Reads U)) : View (p.Reads W) :=
  { given := Party.Reads.map given p v.given, held := s.held p v.held, randomness := v.randomness, now := v.now,
    kept := v.kept }

end Sofar

/-- **An inner order under recursion.** `given` and `above` give the inner prover's input and the openings of the
commitments of the runs the order is in.

- A message the prover sends another party becomes three rounds. The prover makes the message and sends it no one,
  flips a salt and sends it no one, and sends the commitment to the message under the salt by the message's
  deadline. Where the inner order reads the message, the order goes on as at a message of zeros of that length, and
  the way holds the commitment.
- The messages the item above commits that come after the verifier's last message are withheld: those where the rest
  of their run holds neither a message of the verifier's nor a run inside (`verifierAhead`), and since the inner spec has no
  party but the prover and the verifier (`spec`), each such message is the prover's to the verifier. The prover makes
  it and sends it no one, the order goes on as at zeros, and only the outer prover is given it. A message of the
  verifier's or a run after a withheld message, on a way the walk did not take, is the verifier's refusal by name
  (`LATE`).
- A message the verifier sends no one is the verifier's refusal by name: what is proved holds no such message.
- Any other round stays, and its function reads what its party holds of the inner run.
- A run inside is under recursion too, under the id `name` gives it.
- The last round becomes one run of `Out`, on `claim` of the way to it, where the prover's input is `prove` of the
  openings on the way. The verifier accepts where that run and every run inside accepted. -/
def under (C : Com) (Out : Spec) (pp : Out.Params) (name : String → String) (claim : Claim → Out.Statement)
    (prove : Openings → Out.Input) (holds : List Step → Openings → V Unit) :
    {W : Type} → Order W → {U : Type} → (U → W) → (U → Openings) → Sofar → Order U
  | _, .round m next, _, given, above, s =>
    if m.sender == .prover && !m.receivers.isEmpty && !s.ahead && !verifierAhead (next (some (zeros m.size))) then
      .round { sender := m.sender, receivers := [], size := m.size, exact := m.exact, randomness := m.randomness,
               earliest := m.earliest, since := m.since.map s.own, program := m.program, kept := m.kept,
               compute := fun v => m.compute (s.view m.sender given v) } fun _ =>
      under C Out pp name claim prove holds (next (some (zeros m.size))) given above
        { s with steps := s.steps.push .withheld, places := s.places.push (s.size, s.size),
                 opens := s.opens.push (s.size, none), late := true, size := s.size + 1 }
    else if m.sender == .prover && !m.receivers.isEmpty then
      .round { sender := m.sender, receivers := [], size := m.size, exact := m.exact, randomness := m.randomness,
               earliest := m.earliest, since := m.since.map s.own, program := m.program, kept := m.kept,
               compute := fun v => m.compute (s.view m.sender given v) } fun _ =>
      .round (.random .prover [] C.salt) fun _ =>
      .round { sender := .prover, receivers := m.receivers, size := C.size, deadline := m.deadline,
               since := m.since.map s.wire,
               compute := fun v => do
                 if let some why := C.refusal (v.held.bytes s.size) then throw why
                 pure (C.commit (v.held.bytes s.size) (v.held.bytes (s.size + 1))) }
        fun commitment =>
      under C Out pp name claim prove holds (next (commitment.map fun _ => zeros m.size)) given above
        { s with steps := s.steps.push (match commitment with | some c => .hidden c | none => .unread),
                 ahead := commitment.isSome,
                 places := s.places.push (s.size, s.size + 2),
                 opens := if commitment.isSome then s.opens.push (s.size, some (s.size + 1)) else s.opens,
                 size := s.size + 3 }
    else if m.sender == .verifier && m.receivers.isEmpty then .last fun _ => throw COINS
    else if s.late && m.sender == .verifier then .last fun _ => throw LATE
    else
      .round { sender := m.sender, receivers := m.receivers, size := m.size, exact := m.exact,
               randomness := m.randomness, deadline := m.deadline, earliest := m.earliest,
               since := m.since.map s.wire, program := m.program, kept := m.kept,
               compute := fun v => m.compute (s.view m.sender given v) } fun read =>
      under C Out pp name claim prove holds (next read) given above
        { s with steps := s.steps.push (match read with | some bytes => .read bytes | none => .unread),
                 places := s.places.push (s.size, s.size), size := s.size + 1, ahead := false }
  | _, .run id input parties inner next, _, given, above, s =>
    if s.late then .last fun _ => throw LATE else
    .run (name id) (fun u held => (input (given u) (s.held .prover held), above u ++ s.openings held))
      (parties ++ Out.parties).eraseDups
      (under C Out pp name claim prove holds inner (·.1) (·.2) { steps := s.steps.push .into })
      (under C Out pp name claim prove holds next given above
        { s with steps := s.steps.push .ran, places := s.places.push (s.size, s.size), runs := s.runs.push s.size,
                 size := s.size + 1, ahead := false })
  | _, .last _, _, _, above, s =>
    .run Out.id (fun u held => prove (above u ++ s.openings held)) Out.parties
      (Out.order pp (claim ⟨s.steps.toList, holds s.steps.toList⟩)) <|
      .last fun view =>
        let accepted (place : Nat) : Bool := (view.held[place]?.join.map (·.bytes)) == some ACCEPT
        if !s.runs.all accepted then throw INNER else if !accepted s.size then throw OUTER else pure ()

/-- The id of `id` under recursion with `C` and the outer spec `outer`. -/
def name (C : Com) (outer id : String) : String := s!"rec({id},{C.id},{outer})"

/-- **Recursion over `S`**, with the commitment scheme `C` and the outer argument system's spec `Out`. Its statement
and its prover's input are `S`'s, and its order is `S`'s under recursion (`under`): the verifier holds a commitment
where `S`'s verifier holds a message of the prover's from before its own last message, and nothing where it holds one
after it, and each run's bit is that of a run of `Out`, on `claim` of what is to be proved (`holds`). A spec with a party besides a prover and a verifier is the verifier's refusal by name.

The honest run is accepted where `S`'s rounds and its prover's functions do not depend on what `S`'s order reads of
the prover's messages: a prover's function reads those from what the prover holds, and a check reads messages alone. -/
def spec (S : Spec) (C : Com) (Out : Spec) (claim : S.Params → S.Statement → Claim → Out.Statement)
    (prove : Openings → Out.Input) : Spec where
  id := name C Out.id S.id
  Params := S.Params × Out.Params
  Statement := S.Statement
  Input := S.Input
  parties := [.prover, .verifier]
  order pp x :=
    if !(S.parties ++ Out.parties).all fun p => p == .prover || p == .verifier then .last fun _ => throw PARTIES
    else
      under C Out pp.2 (name C Out.id) (claim pp.1 x) prove (holds C (S.order pp.1 x)) (S.order pp.1 x) id
        (fun _ => []) { steps := #[] }

/-- Recursion over a spec with its texts: the parameters are `{"inner": S's, "outer": Out's}`, which `outer` reads. -/
def hosted (S : Hosted) (C : Com) (Out : Spec) (outer : Json → V Out.Params)
    (claim : S.spec.Params → S.spec.Statement → Claim → Out.Statement) (prove : Openings → Out.Input) : Hosted where
  spec := spec S.spec C Out claim prove
  params j := do pure (← S.params (← Flock.J.get j "inner" "rec"), ← outer (← Flock.J.get j "outer" "rec"))
  statement := S.statement
  input := S.input

end Core.Rec
