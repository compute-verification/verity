import verity.protocols.Verity
import verity.protocols.accounting.compute.Compute
import verity.protocols.proof.SPOT
import verity.runtime.Runtime

/-! Four chains copy a zero bit. Each chain is one stage-one block.
    The prover declares their lengths and outputs. The verifier wants
    at least three locally correct chains, with sampling error ≤ 7/8.
    Transparent openings isolate the effect of varying the interaction. -/
set_option autoImplicit false
namespace Rounds.Examples.Declaration
open Verity

def bits (n x : Nat) : Message := (List.range n).map (x.testBit ·)
def number (s : Message) := s.foldr (fun b x => 2*x+b.toNat) 0

-- Two bits per chain specify 1, 2, 4 or 8 real children.
def power (d : Message) (i : Nat) : Fin 4 :=
  ⟨number ((d.drop (2*i)).take 2) % 4, Nat.mod_lt _ (by decide)⟩

-- Both selections refer to a single message fixed before this challenge.
def select (adjacent : Bool) (e : Fin 4) (r : Nat) : List (Fin (2^e.val)) :=
  let index := fun j => (⟨j % (2^e.val),Nat.mod_lt _ (Nat.two_pow_pos _)⟩ : Fin (2^e.val))
  if adjacent && e != 0 then [index r,index (r+1)] else [index r]

def design (adjacent : Bool) (d : Message) : SPOT.SamplingDesign Nat Nat Nat :=
  ⟨List.range 4,List.range 8,fun i => [i],fun i => 2^(power d i).val,
    fun _ r i => select adjacent (power d i) r⟩

def target : Compute.Target := ⟨3,⟨7,8⟩⟩

def maxPositive (d : Message) := Compute.maxPositive (design false d) target.minSurvivors

def again (d : Message) : Bool := maxPositive d > target.error.allowance 32

def policy (d : Message) :=
  d.length == 12 && maxPositive d * maxPositive d ≤ target.error.allowance (32*32)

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
  let n := (design false d).children i
  let y ← d[8+i]?
  return (List.range 7).map fun j => y && j+1 < n && x.change ≤ j

-- The declaration fixes the two ends. Only the intermediate bits come
-- from the reply after the first challenge.
def output (d : Message) (i : Nat) := d[8+i]?.getD false

def atIndex (n : Nat) (t : Message) (y : Bool) (j : Nat) : Option Bool :=
  if j = 0 then some false else if j = n then some y else t[j-1]?

def checkChildren (s : SPOT.SamplingDesign Nat Nat Nat) (d t : Message) (w : Nat × Nat) : Bool :=
  (s.stageOne w.1).all fun i =>
    let f := atIndex (s.children i) t (output d i)
    d[8+i]?.isSome && (s.stageTwo w.1 w.2 i).all fun j => f j.val == f (j.val+1)

-- The verifier independently derives the active rounds from the original
-- declaration. An absent reply aborts. No sample can select a filler bit.
private def verify (adjacent extra : Bool) (xs : List Message) : Bool := Id.run do
  let [d,a,t,b] := xs | return false
  unless a.length == 2 && t.length == 7 && b.length == 3 do return false
  if extra && !again d then return t == filler
  return checkChildren (design adjacent d) d t (number a,number b)

private def sample (extra : Bool) (adjacent := false) : Protocol Input :=
  spot "P" "V" .witness (.first extra,2) (.second extra,3) (commit extra)
    fun _ _ statement => [verdict "V" statement (verify adjacent extra)]

private def build (padded : Bool) := do
  let checks ← if padded then (sample false).followedBy (sample true) 1 else pure (sample false)
  let allowed := fun d => policy d && (padded || !again d)
  period "V" (source "P" Input.witness Witness.declaration) allowed (← checks.conjunction "V" 1) []

private def paired :=
  period "V" (source "P" Input.witness Witness.declaration)
    (fun d => d.length == 12 && Compute.sufficient (design true d) target) (sample false true) []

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

-- Maximize over every intermediate reply before the child challenge.
-- For each layout, vary all four output bits and attain the bound.
private def checkDesigns (adjacent : Bool) : IO Unit := do
  for exponent in List.range 4 do
    let d := bits 8 exponent ++ bits 4 1
    let best := (List.range 128).foldl (fun k t => max k ((List.range 8).countP fun b =>
      verify adjacent false [d,bits 2 0,bits 7 t,bits 3 b])) 0
    unless best + SPOT.SamplingDesign.minDetections (design adjacent d) 0 == 8 do
      throw (IO.userError "incorrect chain bound")
  let mut supported := 0
  let mut repeated := 0
  for layout in List.range 256 do
    let d := bits 12 layout
    let s := design adjacent d
    let mut worst := 0
    for mask in List.range 16 do
      let outputs := bits 4 mask
      if outputs.count true < 2 then continue
      let x : Witness := ⟨bits 8 layout ++ outputs,0⟩
      let mut positives := 0
      for i in s.first do
        let a := bits 2 i
        let some t := commit false x a | throw (IO.userError "missing chain")
        positives := positives + s.second.countP fun b =>
          verify adjacent false [x.declaration,a,t,bits 3 b]
      worst := max worst positives
    unless worst == Compute.maxPositive s target.minSurvivors &&
        (worst ≤ 28) == Compute.sufficient s target do throw (IO.userError "layout bound")
    if worst ≤ 28 then supported := supported + 1
    else if !adjacent && policy d then repeated := repeated + 1
  if adjacent then
    unless supported == 256 do throw (IO.userError "adjacent coverage")
    IO.println s!"SPOT adjacent children cover {supported} layouts"
  else
    unless supported == 113 && repeated == 76 do throw (IO.userError "repetition coverage")
    IO.println s!"SPOT one repetition {supported}, two {repeated}, refused {256-supported-repeated}"

-- Assign four equally likely challenge slots to the four chains with
-- repetition. Every design is evaluated against the original four outputs.
private def allocations : List (List Nat) := Id.run do
  let mut out := []
  for a in List.range 4 do
    for b in List.range 4 do
      for c in List.range 4 do
        for d in List.range 4 do
          if a ≤ b && b ≤ c && c ≤ d then out := [a,b,c,d] :: out
  return out

private def checkWeights : IO Unit := do
  let masks := (List.range 16).filter fun x => (bits 4 x).count true ≥ 2
  let together := fun (x y : List Nat) => (List.zipWith (· * ·) x y).foldl max 0
  let cap := target.error.allowance (32*32)
  let mut one := 0
  let mut second := 0
  let mut both := 0
  for layout in List.range 256 do
    let s := design false (bits 12 layout)
    let row := fun (xs : List Nat) => masks.map fun mask =>
      ({s with first := xs} : SPOT.SamplingDesign Nat Nat Nat).undetected mask.testBit
    let rows := allocations.map row
    let uniform := row s.first
    if rows.any (fun x => x.foldl max 0 ≤ target.error.allowance 32) then one := one + 1
    if rows.any (fun y => together uniform y ≤ cap) then second := second + 1
    if rows.any (fun x => rows.any fun y => together x y ≤ cap) then both := both + 1
    if (List.range 4).map s.children == [2,2,8,8] then
      let weighted := row [2,2,3,3]
      unless together uniform uniform == 900 && together uniform weighted == 840 &&
          uniform.foldl max 0 * weighted.foldl max 0 == 960 do
        throw (IO.userError "common incorrect outputs across repetitions")
  IO.println s!"SPOT weighted layouts: one {one}, uniform then weighted {second}, both weighted {both}"
  unless allocations.length == 35 && masks.length == 11 && one == 161 && second == 243 && both == 251 do
    throw (IO.userError "weighted coverage")

-- The declaration and all four outputs precede both samples. Change the
-- last two outputs, which belong to the longest two chains in each case.
def exercise : IO Unit := do
  checkDesigns false
  checkDesigns true
  checkWeights
  let .ok both := paired | throw (IO.userError "adjacent children")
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
    let bound := Compute.maxPositive (design true changed.declaration) target.minSurvivors
    unless seeds.all (fun r => run both honest r 0) &&
        seeds.countP (fun r => run both changed r 0) == bound do
      throw (IO.userError "compiled adjacent design")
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
