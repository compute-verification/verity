import constructions.Policy.Protocol
import security.Proofs.Protocols.Strategy

/-! Runs by evaluation. The prover has no turn in the graph: it chooses the declaration, so the
    honest prover is a declaration within the limits, and the strategy is any. -/
set_option autoImplicit false
namespace Constructions.Policy.Toy
open Verity Rounds Rounds.Execution

/-- No party has a private input. -/
def NoInput : Inputs := fun _ _ => Empty

/-- One input, then four gates in a chain, each reading the gate before it. -/
def chain : CircuitDescription fun _ => Unit where
  size := 5
  gate
    | ⟨0, _⟩ => .input
    | ⟨n + 1, _⟩ => .apply (arity := 1) () fun _ => ⟨n, Nat.lt_succ_self n⟩
  outputCount := 1
  output _ := 4

/-- A declaration is two bits: whether the input is registered, and whether the four gates are
    two blocks of two or one block of four. Block 0 holds the input. -/
def read : Message → Option (Declared fun _ => Unit)
  | [registered, split] => some
    { circuit := chain
      registered := fun g => registered && g.val == 0
      cost := fun _ => 1
      width := fun _ => 1
      blocks := 3
      blockOf := fun g => if g.val = 0 then 0 else if split && 2 < g.val then 2 else 1 }
  | _ => none

/-- The verdict of a run on a declaration, against a prover that answers nothing. -/
def verdict (l : Limits) (d : Message) : Option Message :=
  ((Strategy.play (I := NoInput) (fun _ => none) "prover" (fun _ {_ _} i => nomatch i)
    (graph read l "verifier") fun _ => some d).run []).1 ()

/-- Two gates a block, and one fresh bit for every two gates. -/
def limits : Limits := ⟨2, 1, 2⟩

-- Two blocks of two: the first reads the registered input, the second one bit of the first.
#guard verdict limits [true, true] == some [true]
-- The same with the input not registered: the first block's one fresh bit is within the rate.
#guard verdict limits [false, true] == some [true]
-- One block of four gates: over `gamma`.
#guard verdict limits [true, false] == some [false]
-- One fresh bit for every three gates: the second block's bit is over the rate.
#guard verdict ⟨2, 1, 3⟩ [true, true] == some [false]
-- With nothing fresh allowed, registering the input does not excuse the second block's read.
#guard verdict ⟨2, 0, 1⟩ [true, true] == some [false]
-- A rate with denominator 0, and a declaration that spells no circuit, are rejected.
#guard verdict ⟨2, 1, 0⟩ [true, true] == some [false]
#guard verdict limits [] == some [false]

end Constructions.Policy.Toy
