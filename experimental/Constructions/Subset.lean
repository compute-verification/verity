import Std.Data.HashMap

namespace Verity.SPOT

-- A word has at least 64 bits of slack. Use the current range for each step.
private def width (n : Nat) := (n.log2 + 72) / 8

/-- Public challenge size for a single subset sample without replacement. -/
def challengeBytes (population count : Nat) := 2 * count * width population + 64

private def uniform (n : Nat) (bytes : ByteArray) (start : Nat) : Option (Nat × Nat) := do
  let w := width n
  let space := 2 ^ (8 * w)
  let limit := space - space % n
  for i in [0:(bytes.size - start) / w] do
    let pos := start + i*w
    let mut x := 0
    for j in [pos:pos+w] do x := x * 256 + (← bytes[j]?).toNat
    if x < limit then return (x % n, pos + w)
  none

/-- Partial Fisher–Yates. Retain just the swaps in the unselected suffix.
    Exhaustion refuses the sample. The child gets the original block indices
    in ascending order, independent of selection order. -/
def subset (population count : Nat) (challenge : ByteArray) : Option (Array Nat) := do
  guard (count ≤ population && challenge.size == challengeBytes population count)
  let mut swaps : Std.HashMap Nat Nat := {}
  let mut selected := #[]
  let mut pos := 0
  for i in [0:count] do
    let (offset,next) ← uniform (population - i) challenge pos
    let j := i + offset
    selected := selected.push (swaps.getD j j)
    swaps := swaps.insert j (swaps.getD i i)
    pos := next
  return selected.qsort (· < ·)

end Verity.SPOT
