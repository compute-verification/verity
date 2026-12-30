module

public import verity.protocols.proof.Sampling
public import Std.Data.HashMap

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false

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

/-- Sample k different children across all selected parents, each with
    width children. Keep only the parents and the sampled positions.
    The sampler never expands the circuit or enumerates challenge strings. -/
def withoutReplacement {A B : Type} [DecidableEq B] (parents : A → List B)
    (width k : Nat) : SamplingDesign A ByteArray (fun _ : B => width) :=
  .joint parents fun a coins => do
    let bs := (parents a).toArray
    let positions ← subset (bs.size * width) k coins
    positions.toList.mapM fun i => do
      if h : 0 < width then
        return ⟨← bs[i / width]?, ⟨i % width, Nat.mod_lt i h⟩⟩
      else none

/-- Omit one group, then sample a fixed-size subset of all remaining children. -/
def omitOne (groups width k : Nat) :
    SamplingDesign (Fin groups) ByteArray (SPOT.Partition.uniform groups width).children :=
  withoutReplacement (fun a => (List.finRange groups).erase a) width k

end Verity.SPOT
