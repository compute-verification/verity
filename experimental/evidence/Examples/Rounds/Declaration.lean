module

public import evidence.Reference.Recursion
public import evidence.Examples.Rounds.Disclosure
public import verity.protocols.accounting.compute.Compute
public import verity.protocols.proof.SPOT
public import verity.runtime.Runtime
public import verity.protocols.proof.Normalize

/-! Four chains copy a zero bit. Each chain is one stage-one block.
    The prover declares their lengths and outputs. The verifier wants
    at least three locally correct chains, with sampling error ≤ 7/8.
    Transparent openings isolate the effect of varying the interaction. -/

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false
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

def design (adjacent : Bool) (d : Message) : SPOT.Table Nat Nat Nat :=
  ⟨List.range 4,List.range 8,fun i => [i],fun i => 2^(power d i).val,
    fun _ r i => select adjacent (power d i) r⟩

def threshold : Compute.Threshold := ⟨3,⟨7,8⟩⟩

def maxUndetected (d : Message) := Compute.maxUndetected (design false d) threshold.minSurvivors

def again (d : Message) : Bool := maxUndetected d > threshold.error.allowance 32

def policy (d : Message) :=
  d.length == 12 && maxUndetected d * maxUndetected d ≤ threshold.error.allowance (32*32)

structure Witness where
  declaration : Message
  -- Each incorrect chain changes from zero to one at this child.
  change : Nat := 0

inductive Input : Inputs where
  | blind (i : Nat) : Input "P" Message
  | witness : Input "P" Witness
  | first (extra : Bool) : Input "V" Message
  | second (extra : Bool) : Input "V" Message

def filler := List.replicate 7 false

private def commit (x : Witness) (a : Message) : Option Message := do
  let d := x.declaration
  let i := number a
  let n := (design false d).children i
  let y ← d[8+i]?
  return (List.range 7).map fun j => y && j+1 < n && x.change ≤ j

-- The declaration fixes the two ends. Only the intermediate bits come
-- from the reply after the first challenge.
def output (d : Message) (i : Nat) := d[8+i]?.getD false

def atIndex (n : Nat) (t : Message) (y : Bool) (j : Nat) : Option Bool :=
  if j = 0 then some false else if j = n then some y else t[j-1]?

def checkChildren (s : SPOT.Table Nat Nat Nat) (d t : Message) (w : Nat × Nat) : Bool :=
  (s.selected w).all fun ⟨i,j⟩ =>
    let f := atIndex (s.children i) t (output d i)
    d[8+i]?.isSome && f j.val == f (j.val+1)

def verify (adjacent : Bool) (xs : List Message) : Bool := Id.run do
  let [d,a,t,b] := xs | return false
  unless a.length == 2 && t.length == 7 && b.length == 3 do return false
  let s := design adjacent d
  return (s.decode a b).any (checkChildren s d t)

-- Delay both local checks until the final verdict. Each repetition
-- shares only the declaration at position zero with the other.
private def sample (extra : Bool) (reply := commit) : RoundList Input :=
  spotPrefix "P" "V" .witness (.first extra,2) (.second extra,3) reply

private def declaration := (source "P" Input.witness Witness.declaration).unmark
private def start := declaration ++ sample false

private def finish (body : RoundList Input) (check : List Message → Bool) :=
  body ++ [verdict "V" (List.range body.length) check]

private def twice (reply : Witness → Message → Option Message) :=
  sample false ++ (sample true reply).under (sample false).length 1

def checkOnce (xs : List Message) : Bool :=
  xs.head?.any (fun d => policy d && !again d) && verify false xs

def checkTwice (xs : List Message) : Bool :=
  xs.head?.any fun d => policy d && again d && verify false (xs.take 4) &&
    verify false (d :: xs.drop 4)

/-- Reference family. The declaration selects one member before sampling. -/
def inner (d : Message) : RoundList Input :=
  if again d then finish (declaration ++ twice commit) checkTwice else finish start checkOnce

-- One declared message drives both the choice of repetition and the check.
private abbrev Graph (X Y : Type) := Protocol (Send Input "P" "V") X Y

private def proof (extra : Bool) : Graph (Fin 1) (Fin 1) :=
  let stages : Graph (Fin 1) (Fin 4) := spotStages (.verifier (.first extra,2))
    (.prover 7 .witness fun x r => commit x (r 1)) (.verifier (.second extra,3))
  let check : Graph (Fin 4) (Fin 1) :=
    .letOp (.compute (WireFn.single fun xs => [verify false (List.ofFn xs)])) id (.ret fun _ => .inr ())
  check.comp stages

private def argument : Graph (Fin 0) Unit :=
  .step (.prover 12 .witness fun x _ => some x.declaration) #v[] <|
  (proof false).append <|
  .letOp (.compute (n := 1) (WireFn.single fun xs => [again (xs 0)])) (fun _ => 0) <|
  .cond (.inr ()) ((proof true).rewire fun _ => .inl 0) (.ret fun _ => .inl 1) <|
  .letOp (.compute (n := 3) (WireFn.single fun xs =>
      [policy (xs 0) && xs 1 == [true] && xs 2 == [true]]))
    (fun i => match i.val with | 0 => .inl (.inl 0) | 1 => .inl (.inl 1) | _ => .inr 0) (.ret Sum.inr)

def padded : RoundList Input := (Normalize.schedule argument).protocol

-- Transparent openings exercise the recursion interface only.
private def wrapped : Except String (Rounds.Protocol (Rounds.Local Input) (Fin 0) Unit) :=
  argument |> recurse Input.blind (fun _ m _ => m) (discloseGraph "P" "V")

private def paired := finish start fun xs =>
  xs.head?.any (fun d => d.length == 12 && Compute.checkCoverage (design true d) threshold) &&
  verify true xs

private def supply (x : Witness) (r s : Nat) : Provider Input (Except String) :=
  fun {_ _} req => match req with
  | .blind _ => pure (some [])
  | .witness => pure (some x)
  | .first extra => pure (some (bits 2 (if extra then s else r)))
  | .second extra => pure (some (bits 3 ((if extra then s else r) / 4)))

private def runGraph (g : Rounds.Protocol (Rounds.Local Input) (Fin 0) Unit) (x : Witness) (r s : Nat) : Bool :=
  let out := runFlow g (supply x r s) (fun _ _ => pure ()) Fin.elim0
  out.toOption.any fun f => f () == some [true]

private def run (g : RoundList Input) (x : Witness) (r s : Nat) : Bool :=
  (g.results (supply x r s)).toOption == some [some [true]]

-- The common prefix ends before the short protocol combines its results.
private def throughFirst := start.length

private def prefixOf (g : RoundList Input) (x : Witness) (r s : Nat) :=
  (g.run (supply x r s)).toOption.map (·.extract 0 throughFirst)

-- Select the first chain, then the last child of the last chain. Override
-- only the prover's second reply. The verifier still uses the original d.
private def overrideSecond (g : RoundList Input) (x : Witness) (reply : Option Message) :=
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
      verify adjacent [d,bits 2 0,bits 7 t,bits 3 b])) 0
    unless best + SPOT.Table.minDetections (design adjacent d) 0 == 8 do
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
        let some t := commit x a | throw (IO.userError "missing chain")
        positives := positives + s.second.countP fun b =>
          verify adjacent [x.declaration,a,t,bits 3 b]
      worst := max worst positives
    unless worst == Compute.maxUndetected s threshold.minSurvivors &&
        (worst ≤ 28) == Compute.checkCoverage s threshold do throw (IO.userError "layout bound")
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
  let cap := threshold.error.allowance (32*32)
  let mut one := 0
  let mut second := 0
  let mut both := 0
  for layout in List.range 256 do
    let s := design false (bits 12 layout)
    let row := fun (xs : List Nat) => masks.map fun mask =>
      ({s with first := xs} : SPOT.Table Nat Nat Nat).undetected mask.testBit
    let rows := allocations.map row
    let uniform := row s.first
    if rows.any (fun x => x.foldl max 0 ≤ threshold.error.allowance 32) then one := one + 1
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
  let .ok recursive := wrapped | throw (IO.userError "padded SPOT through recursion")
  let live := Protocol.direct argument
  let g := padded
  let short := finish start checkOnce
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
    let raw := inner changed.declaration
    unless (raw.project "V").length == (if again changed.declaration then 5 else 3) do
      throw (IO.userError "selected schedule")
    let bound := Compute.maxUndetected (design true changed.declaration) threshold.minSurvivors
    unless seeds.all (fun r => run paired honest r 0) &&
        seeds.countP (fun r => run paired changed r 0) == bound do
      throw (IO.userError "compiled adjacent design")
    let mut positive := 0
    for r in seeds do
      for s in seeds do
        let yes := run g changed r s
        unless yes == runGraph live changed r s && yes == run raw changed r s &&
            yes == runGraph recursive changed r s do
          throw (IO.userError "different verdict after padding or recursion")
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
