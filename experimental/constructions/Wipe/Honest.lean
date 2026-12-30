module

public import constructions.Wipe.Protocol
public import constructions.Common.Commit
public import security.Proofs.Protocols.Strategy
meta import constructions.Wipe.Protocol
meta import constructions.Common.Commit
meta import security.Proofs.Protocols.Strategy

/-! The honest parties on Core's execution: the devices as providers of their private inputs, the
    honest prover, and runs by evaluation at toy parameters. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.Wipe
open Rounds Rounds.Execution Constructions.Common

/-- What the two attesters hold and measure in one session. -/
structure Attesters where
  secret : Message
  coins : Message
  key : Message
  fillEnd : Nat
  times : List (Nat × Nat)
  mark : Message := []
  egress : Nat := 0

/-- The devices' answers to their private inputs, the same at every turn. -/
def Attesters.inputs (d : Attesters) (_ : Nat) : Provider Ask Id := fun
  | .secret => some d.secret
  | .coins => some d.coins
  | .key => some d.key
  | .clock => some (d.fillEnd, d.times)
  | .mark => some d.mark
  | .count => some d.egress

/-- The verdict of a run on a session id: party p replies by σ, and every other party follows the
    graph. -/
def verdict (S : Scheme) (P : Params) (σ : Strategy) (p : Party) (d : Attesters) (session : Message) : Option Message :=
  outcome σ p d.inputs session (graph S P)

/-- **The honest prover**: it acknowledges the fill, answers each read from the fill it kept, and
    relays the record and the signature. -/
def honest (P : Params) : Strategy := .turns fun i xs =>
  if i = 0 then some [] else if i ≤ P.reads then honestReply P xs else xs.head?

namespace Toy

/-- The kit's toy hash, of a message's bits. -/
def digest (m : Message) : Nat := Common.Toy.mix (m.map Bool.toNat)

/-- Toy primitives: 8-bit labels, a signature that is a keyed checksum, a commitment that is one too. -/
def scheme : Scheme where
  label secret i := word 8 (digest secret * 31 + i * 7 + 3)
  index coins n j := (digest coins + 5 * j) % n
  commit session coins := word 16 (digest (session ++ coins))
  opening coins _ := coins
  opens session commitment _ opening := commitment == word 16 (digest (session ++ opening))
  sign key session record := word 16 (digest (key ++ session ++ record))
  verify pk session record signature := signature == word 16 (digest (pk ++ session ++ record))

def key : Message := word 8 201

/-- Four labels, three reads, a deadline of 10. -/
def params : Params := ⟨4, 8, 3, 10, [key], false, 0, 1⟩
def counted : Params := {params with counted := true}

def attesters : Attesters := ⟨word 8 77, word 8 5, key, 100, [(100, 104), (110, 119), (120, 121)], word 8 9, 3⟩
def session : Message := word 8 42

-- The honest run is accepted, as the graph's own program and as a `Strategy`, counted or not.
#guard verdict scheme params (fun _ => none) "" attesters session = some [true]
#guard verdict scheme params (honest params) PROVER attesters session = some [true]
#guard verdict scheme counted (honest counted) PROVER attesters session = some [true]

-- A prover that answers the second read with another label: the attester aborts, and nothing is accepted.
#guard verdict scheme params (fun d => (honest params d).map fun m => if d.length = 3 then word 8 0 else m)
  PROVER attesters session = none

-- A late answer: the attester signs a late record, which the verifier rejects.
#guard verdict scheme params (honest params) PROVER {attesters with times := [(100, 104), (110, 121), (120, 121)]}
  session = some [false]

-- A record the prover alters is rejected: the signature is of another record.
#guard verdict scheme params (fun d => (honest params d).map fun m => if d.length = 5 then m ++ [true] else m)
  PROVER attesters session = some [false]

-- A key the verifier does not trust is rejected.
#guard verdict scheme {params with trusted := []} (honest params) PROVER attesters session = some [false]

-- A counted wipe whose record carries no start mark is rejected.
#guard verdict scheme counted (honest counted) PROVER {attesters with mark := []} session = some [false]

end Toy
end Constructions.Wipe
