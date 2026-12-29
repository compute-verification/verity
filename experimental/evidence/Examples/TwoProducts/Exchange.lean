import verity.protocols.proof.Recursion
import verity.runtime.Runtime

/-! A round threads two public wires through Core's existing Interaction.
    Only finish converts that state into a verifier verdict. -/
set_option autoImplicit false
namespace Demo
open Rounds

/-- Transform the entire second component once, using the same challenge. -/
def mapResponse {X C Y R S : Type} (h : C → R → S) (f : X → C → Y × R)
    (x : X) (c : C) : Y × S :=
  Prod.map id (h c) (f x c)

abbrev Triple := Bool × Bool × Bool
abbrev Digest (w : Nat) := Fin (2^w)

def pack (x : Triple) : Message := [x.1, x.2.1, x.2.2]
def unpack : Message → Option Triple
  | [a,b,c] => some (a,b,c)
  | _ => none

variable {w : Nat} {Y : Type}

def encode (d : Digest w) : Message := List.ofFn (BitVec.ofFin d).getLsb

abbrev Reply := Message → Message → Option Message

inductive Input : Inputs where
  | challenge : Input "V" Message
  | reply : Input "P" Reply
  | blind (i : Nat) : Input "P" Message

abbrev Inner := Interaction Input "P" "V" (Fin 1) Unit

/-- The same function specifies the honest reply and the verifier's expected
    digest. The actual prover can supply any strategy or refuse. -/
def honest (f : Triple → Triple → Y × Digest w) : Reply := fun x c => do
  let (_, r) := f (← unpack x) (← unpack c)
  return encode r

/-- The two wires carry the public statement and the running verdict. -/
abbrev Round := Interaction Input "P" "V" (Fin 2) (Fin 2)

/-- Both messages must be available before the next challenge. The prover
    sees the statement and the challenge, never the verifier's running bit. -/
def round (challengeWidth replyWidth : Nat) (expected : Reply) : Round :=
  .step (.challenge (.challenge, challengeWidth)) #v[0, 1] <|
  .step (.reply replyWidth .reply fun send xs => send (xs 0) (xs 1)) #v[0, 2] <|
  .step (.compute fun xs =>
    [xs 1 == [true] && expected (xs 0) (xs 2) == some (xs 3)]) #v[0, 1, 2, 3] <|
  .ret #v[0, 4].get

def digestRound (f : Triple → Triple → Y × Digest w) :=
  round 3 w (honest f)

def finish (p : Round) : Inner :=
  .step (.compute fun _ => [true]) #v[0] <|
  p.pipe (.ret fun _ => 1)

def provider (challenge : Message) (send : Reply) (blind : Nat → Message) :
    Provider Input Id := fun { _ _ } req => match req with
  | .challenge => some challenge
  | .reply => some send
  | .blind i => some (blind i)

/-- The result distinguishes refusal from a negative verdict. -/
def play (p : Inner) (x c : Triple) (send : Reply) : Option Message :=
  (runFlow p Move.action (provider (pack c) send (fun _ => []))
    (fun _ _ => ()) (fun _ => some (pack x))) ()

end Demo
