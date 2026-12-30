module

public import constructions.Policy.Protocol
public import constructions.Common.Chain
meta import constructions.Policy.Protocol
meta import constructions.Common.Chain

/-! Runs by evaluation at toy parameters. The prover has no turn in the graph: it chooses the
    declaration, so the honest prover is a declaration within the limits. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.Policy.Toy
open Verity Rounds Rounds.Execution Common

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
def verdict (l : Params) (d : Message) : Option Message :=
  outcome (I := NoInput) (fun _ => none) "prover" (fun _ {_ _} i => nomatch i) d (graph read l "verifier")

/-- Two gates a block, and one fresh bit for every two gates. -/
def limits : Params := ⟨2, 1, 2⟩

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
