import constructions.Wipe.Open

/-! The wipe at the parameters of record, by evaluation: what an accept publishes, counted or not. The
    counted wipe is the same protocol at `counted := true` (`Toy.counted` runs it in `Honest.lean`). -/
set_option autoImplicit false
namespace Constructions.Wipe
open Rounds

/-- Onsite's list: 4 labels of 512 bits, 3 reads, one tier of 256 bytes. -/
def listed : Params := {labels := 4, bits := 512, reads := 3, limit := 3000000, trusted := []}

/-- An H200 filled whole: 141 GiB of labels, 2906 reads, ratio 33, counted. -/
def h200 : Params :=
  {labels := 2365587456, bits := 512, reads := 2906, limit := 1000, trusted := [], counted := true, ratio := 33}

-- Not counted: all 2,048 bits of memory may survive, certified false.
#guard published listed none = ⟨false, 2048⟩

-- Counted, with a count of e bits out: 39,068,035,213 + e bits, certified.
#guard samples 33 2906 && !samples 34 2906
#guard published h200 (some 8388608) = ⟨true, 39068035213 + 8388608⟩

-- The list's parameters counted would bound little: 1,671 of 2,048 bits before the egress.
#guard threshold listed = 1671

-- The server a strategy is, at the toy parameters: one that holds the fill whole is accepted.
def whole : Server Unit (List Message) := ⟨fun _ L => L, fun L _ i => L.getD i [], fun _ _ => ()⟩

#guard verdict Toy.scheme Toy.params (whole.strategy Toy.params ()) PROVER Toy.device Toy.session = some [true]

end Constructions.Wipe
