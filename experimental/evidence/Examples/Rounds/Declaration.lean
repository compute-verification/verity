import verity.protocols.Verity
import verity.protocols.proof.SPOT
import verity.runtime.Runtime

/-! Four chains copy a zero bit. Each chain is one stage-one block.
    The prover declares their lengths and outputs. The verifier wants
    at least three locally correct chains, with sampling error ≤ 7/8.
    Transparent openings isolate the effect of varying the interaction. -/
set_option autoImplicit false
namespace Rounds.Examples.Declaration

private def bits (n x : Nat) : Message := (List.range n).map (x.testBit ·)
private def number (s : Message) := s.foldr (fun b x => 2*x+b.toNat) 0

-- Two bits per chain specify 1, 2, 4 or 8 real children.
private def widths (d : Message) :=
  (List.range 4).map fun i => 2 ^ number ((d.drop (2*i)).take 2)

-- Of 4 × 8 equiprobable challenge pairs, an incorrect chain of length
-- n costs at least 8/n pairs. Two incorrect chains cost their sum.
def maxPositive (d : Message) :=
  let counts := ((widths d).map (8 / ·)).mergeSort
  32 - (counts.take 2).sum

def again (d : Message) : Bool := maxPositive d > 28

def policy (d : Message) :=
  d.length == 12 && maxPositive d * maxPositive d ≤ 28 * 32

private structure Witness where
  declaration : Message
  -- Each incorrect chain changes from zero to one at this child.
  change : Nat := 0

private inductive Input : Inputs where
  | witness : Input "P" Witness
  | first (extra : Bool) : Input "V" Message
  | second (extra : Bool) : Input "V" Message

private def filler := List.replicate 7 false

private def commit (extra : Bool) (x : Witness) (a : Message) : Option Message := do
  let d := x.declaration
  if extra && !again d then return filler
  let i := number a
  let n ← (widths d)[i]?
  let y ← d[8+i]?
  return (List.range 7).map fun j => y && j+1 < n && x.change ≤ j

-- The verifier independently derives the active rounds from the original
-- declaration. An absent reply aborts. No sample can select a filler bit.
private def verify (extra : Bool) (xs : List Message) : Bool := Id.run do
  let [d,a,t,b] := xs | return false
  unless a.length == 2 && t.length == 7 && b.length == 3 do return false
  if extra && !again d then return t == filler
  let i := number a
  let some n := (widths d)[i]? | return false
  let some y := d[8+i]? | return false
  let j := number b % n
  let trace := [false] ++ t.take (n-1) ++ [y]
  return trace[j]? == trace[j+1]?

private def sample (extra : Bool) : Protocol Input :=
  spot "P" "V" .witness (.first extra) (.second extra) (commit extra)
    fun _ _ statement => [verdict "V" statement (verify extra)]

private def build (padded : Bool) := do
  let checks ← if padded then (sample false).followedBy (sample true) 1 else pure (sample false)
  let allowed := fun d => policy d && (padded || !again d)
  period "V" (source "P" Input.witness Witness.declaration) allowed (← checks.conjunction "V" 1) []

private def supply (x : Witness) (r s : Nat) : Provider Input (Except String) :=
  fun {_ _} req => match req with
  | .witness => pure (some x)
  | .first extra => pure (some (bits 2 (if extra then s else r)))
  | .second extra => pure (some (bits 3 ((if extra then s else r) / 4)))

private def run (g : Protocol Input) (x : Witness) (r s : Nat) : Bool :=
  (g.results (supply x r s)).toOption == some [some [true]]

-- The common prefix ends before the short protocol combines its results.
private def throughFirst := 2 + (sample false).length

private def prefixOf (g : Protocol Input) (x : Witness) (r s : Nat) :=
  (g.run (supply x r s)).toOption.map (·.extract 0 throughFirst)

-- Select the first chain, then the last child of the last chain. Override
-- only the prover's second reply. The verifier still uses the original d.
private def overrideSecond (g : Protocol Input) (x : Witness) (reply : Option Message) :=
  let history := g.interact fun i round xs =>
    if round.party == "P" && i ≥ throughFirst then pure reply
    else round.respond (supply x 0 31) xs
  history.toOption.map fun h => g.outputs.map fun i => h[i]?.join

-- For each length, maximize over every reply fixed before the second
-- challenge. Then check the two least detectable errors for every layout.
private def checkDesigns : IO Unit := do
  for exponent in List.range 4 do
    let d := bits 8 exponent ++ bits 4 1
    let best := (List.range 128).foldl (fun k t => max k ((List.range 8).countP fun b =>
      verify false [d,bits 2 0,bits 7 t,bits 3 b])) 0
    unless best == 8 - 8 / (2 ^ exponent) do throw (IO.userError "incorrect chain bound")
  let mut counts := (0,0,0)
  for layout in List.range 256 do
    let d := bits 12 layout
    let mut worst := 0
    for mask in List.range 16 do
      let outputs := bits 4 mask
      if outputs.count true < 2 then continue
      let x : Witness := ⟨bits 8 layout ++ outputs,0⟩
      let mut positives := 0
      for i in List.range 4 do
        let a := bits 2 i
        let some t := commit false x a | throw (IO.userError "missing chain")
        positives := positives + (List.range 8).countP fun b =>
          verify false [x.declaration,a,t,bits 3 b]
      worst := max worst positives
    unless worst == maxPositive d && (worst > 28) == again d && (worst*worst ≤ 896) == policy d do
      throw (IO.userError "layout bound")
    let (one,two,refused) := counts
    counts := if !policy d then (one,two,refused+1)
      else if again d then (one,two+1,refused) else (one+1,two,refused)
  let (one,two,refused) := counts
  IO.println s!"SPOT layouts with one repetition {one}, two {two}, refused {refused}"

-- The declaration and all four outputs precede both samples. Change the
-- last two outputs, which belong to the longest two chains in each case.
def exercise : IO Unit := do
  checkDesigns
  let .ok g := build true | throw (IO.userError "two repetitions")
  let .ok short := build false | throw (IO.userError "one repetition")
  let seeds := List.range 32
  let cases := [([2,2,2,2],896),([1,1,2,3],841),([1,1,3,3],0)]
  for (powers,expected) in cases do
    let sizes := powers.flatMap (bits 2)
    let honest : Witness := ⟨sizes ++ List.replicate 4 false,0⟩
    let changed : Witness := ⟨sizes ++ [false,false,true,true],0⟩
    unless overrideSecond g honest none == some [none] do throw (IO.userError "aborted reply")
    unless overrideSecond g changed (some filler) == some [some [!again changed.declaration]] do
      throw (IO.userError "prover chose the number of samples")
    if !again changed.declaration then
      unless overrideSecond g honest (some (List.replicate 7 true)) == some [some [false]] do
        throw (IO.userError "noncanonical filler")
    let mut positive := 0
    for r in seeds do
      for s in seeds do
        let yes := run g changed r s
        positive := positive + yes.toNat
        unless run g honest r s == (expected != 0) do throw (IO.userError "honest declaration")
        if !again changed.declaration then
          unless yes == run short changed r 0 do throw (IO.userError "inactive suffix")
          unless prefixOf g changed r s == prefixOf short changed r 0 do
            throw (IO.userError "changed prefix")
    unless positive == expected do throw (IO.userError s!"unexpected count {positive}")
    if expected == 841 then
      unless !run short honest 0 0 do throw (IO.userError "insufficient short schedule")
      unless seeds.countP (fun r => run g {changed with change := 1} r 0) == 29 do
        throw (IO.userError "shifted incorrect child")
      unless seeds.countP (fun r => run g changed r r) == 29 do
        throw (IO.userError "reused challenge control")
  IO.println "SPOT passed fixed-schedule checks for one repetition, two repetitions and insufficient coverage"

end Rounds.Examples.Declaration
