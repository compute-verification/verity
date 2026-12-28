import constructions.Spot.Protocol
import verity.protocols.proof.Normalize

/-! Runs by evaluation, at no stage and at one, two and three, over a base argument that only reads
    its statement. The declaration is a string of bits and a statement is one bit, true when correct.
    Each challenge is one bit and keeps one half of the bits still selected. -/
set_option autoImplicit false
namespace Spot.Toy
open Verity Rounds

inductive Ask : Inputs where
  | work : Ask "P" Unit
  | coin : Ask "V" Message

/-- The base argument: no message, and the verdict is the statement's bit. -/
def base : Interaction Ask "P" "V" (Fin 1) (Fin 1) :=
  .apply (.compute fun xs => [xs 0 == [true]]) id (.ret fun _ => .inr ())

/-- A stage whose reply is one bit, and the stage that closes the selection. -/
def inner : Stage Ask "V" Unit := ⟨(.coin, 1), some ⟨1, fun _ _ => some [true]⟩⟩
def closing : Stage Ask "V" Unit := ⟨(.coin, 1), none⟩

/-- The bits still selected after the messages that follow the declaration. -/
def narrow (bits : List Bool) : List Message → List Bool
  | [] => bits
  | [c] => if c == [true] then bits.drop (bits.length / 2) else bits.take (bits.length / 2)
  | c :: _ :: rest =>
    narrow (if c == [true] then bits.drop (bits.length / 2) else bits.take (bits.length / 2)) rest

def select : List Message → Option (List Message)
  | [] => none
  | d :: rest => some ((narrow d rest).map fun b => [b])

/-- The verifier's verdict on the public messages of a run of the stages. -/
def verdict (ss : List (Stage Ask "V" Unit)) (messages : List Message) : Bool :=
  (normalize (spot Ask.work ss select 8 fun _ => base)).decide messages

def honest : Message := List.replicate 8 true
/-- Bit 2 is incorrect. -/
def cheating : Message := [true, true, false, true, true, true, true, true]

-- No stage: the base argument runs on every statement.
#guard verdict [] [honest]
#guard !verdict [] [cheating]

-- One stage: the challenge keeps the lower or the upper four bits.
#guard verdict [closing] [honest, [false]]
#guard !verdict [closing] [cheating, [false]]
#guard verdict [closing] [cheating, [true]]

-- Two stages, the shape of Core's `Rounds.spot`: challenge, reply, challenge.
#guard verdict [inner, closing] [honest, [false], [true], [true]]
#guard !verdict [inner, closing] [cheating, [false], [true], [true]]
#guard verdict [inner, closing] [cheating, [false], [true], [false]]

-- Three stages. One of the eight sequences of challenges selects the incorrect bit.
#guard verdict [inner, inner, closing] [honest, [false], [true], [true], [true], [false]]
#guard !verdict [inner, inner, closing] [cheating, [false], [true], [true], [true], [false]]
#guard verdict [inner, inner, closing] [cheating, [false], [true], [true], [true], [true]]

-- A reply of the wrong width is rejected.
#guard !verdict [inner, closing] [honest, [false], [], [true]]

end Spot.Toy
