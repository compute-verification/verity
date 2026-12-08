module

public import Spot.RunSpec
public import CoreProtocol.RecExample
meta import Spot.RunSpec
meta import CoreProtocol.RecExample

/-!
SPOT over a toy argument system (`RunSpec.spec`), over that one under recursion, and recursion over SPOT over it,
with their guards. `spot-spec-example` hosts the first two.
-/

@[expose] public section

namespace Spot.Test.RunSpec

open Lean (Json)
open Flock (V)
open Core (Party Held Order Spec Hosted Device Run)
open Core.SpecExample (refusals rising audit recOf hostedRec MOST)
open Spot.RunSpec

/-- Bytes in a block of the toy's trace. -/
def BLOCK : Nat := 4

def DIGEST : Nat := 64

def REVEAL_DIGEST : String := "reveal: a block is not the one its digest names"

def REVEAL_BLOCK : String := "reveal: a block's last byte is not the sum of those before it"

/-- A block is correct: its last byte is the sum of those before it. -/
def correct (b : ByteArray) : Bool :=
  (b.extract 0 (b.size - 1)).foldl (· + ·) 0 == b.get! (b.size - 1)

/-- A toy argument system, with no zero knowledge. The statement is a list of digests. The prover sends a block for
each, which are its input, and the verifier accepts where each block's SHA-512 is its digest and each block is
correct. -/
def reveal : Spec where
  id := "example/reveal"
  Params := Unit
  Statement := Array ByteArray
  Input := ByteArray
  parties := [.prover, .verifier]
  order _ digests :=
    .round { sender := .prover, receivers := [.verifier], size := digests.size * BLOCK,
             compute := fun view => pure view.given }
      fun blocks =>
    .last fun _ => do
      for i in [0:digests.size] do
        let b := (blocks.getD .empty).extract (i * BLOCK) ((i + 1) * BLOCK)
        if Flock.Sha512.hash b != digests[i]! then throw REVEAL_DIGEST
        if !correct b then throw REVEAL_BLOCK

/-- The blocks the levels leave selected among `blocks`: a level's units name blocks among those the level before it
left. -/
def selected (blocks : Nat) (units : Array (Array Nat)) : Array Nat :=
  units.foldl (fun among us => us.filterMap (among[·]?)) (Array.range blocks)

def blockAt (trace : ByteArray) (i : Nat) : ByteArray := trace.extract (i * BLOCK) ((i + 1) * BLOCK)

/-- The toy's commitment at a level: the SHA-512 of each block the levels before it left selected, in order. -/
def commitment (trace : ByteArray) (before : Array (Array Nat)) : ByteArray :=
  (selected (trace.size / BLOCK) before).foldl (fun out i => out ++ Flock.Sha512.hash (blockAt trace i)) .empty

/-- The statement of `reveal`'s run: the digests the last level's commitment holds at the blocks it samples. -/
def digests (_ : Unit) (left : Array Sampled) : Array ByteArray :=
  match left.back? with
  | some last => last.units.map fun u => last.commitment.extract (u * DIGEST) ((u + 1) * DIGEST)
  | none => #[]

/-- The prover's input to `reveal`'s run: the trace's blocks that every level left selected, one after another. -/
def blocks (trace : ByteArray) (left : Array Sampled) : ByteArray :=
  if left.isEmpty then .empty
  else (selected (trace.size / BLOCK) (left.map (·.units))).foldl (fun out i => out ++ blockAt trace i) .empty

/-- SPOT over `reveal`: the prover's input is the trace. -/
def spotReveal : Spec := spec reveal digests blocks

/-- A level of `k` units among `population`, each sample equally likely, with the toy's commitment. -/
def level (population k : Nat) : Level := { commitment := population * DIGEST, population, design := .subset k }

/-- The device's `COMMIT` on `trace`, from what it is handed (`asked`). -/
def commit (trace : ByteArray) (handed : ByteArray) : V ByteArray := do
  let j ← Flock.JsonParse.parse ((String.fromUTF8? handed).getD "")
  let before ← (← Flock.J.arr j "sampled" "commit").mapM fun us => do
    (← Flock.J.asArr us "commit").mapM (Flock.J.asNat · "commit")
  pure (commitment trace before)

/-- A device for the guards: its fresh bytes and its clock are `rising`'s, but for `coins` where it gives some, and
its `COMMIT` is the toy's commitment of `committed`. -/
def device (committed : ByteArray) (coins : Option ByteArray := none) : Party → Nat → Device := fun p i =>
  { rising p i with
    randomness := fun n => (coins.map (·.extract 0 n)).or ((rising p i).randomness n)
    program := fun id name handed =>
      if name == COMMIT then commit committed handed else throw (Core.programRefusal id name) }

def trace : ByteArray := ⟨#[1, 2, 3, 6, 0, 0, 0, 0, 5, 5, 5, 15, 9, 1, 0, 10]⟩

/-- `trace`, but for block 2, whose last byte is not its sum. -/
def incorrect : ByteArray := ⟨#[1, 2, 3, 6, 0, 0, 0, 0, 5, 5, 5, 16, 9, 1, 0, 10]⟩

def one : Params Unit := { levels := [level 4 2], inner := () }

/-- A run of `spotReveal` at one level, where the prover's input is `held` and its device commits to `committed`. -/
def run (held : ByteArray) (committed : ByteArray := held) (coins : Option ByteArray := none) : Run :=
  spotReveal.honest one () (Party.given held) (device committed coins) 32

/-- Coins that sample the units 0 and 1 of four, and coins that sample 2 and 3. -/
def first : ByteArray := ⟨Array.replicate (level 4 2).coins 0⟩

def second : ByteArray := ⟨(Array.range (level 4 2).coins).map fun i => if i % 9 == 8 then (2 : UInt8) else 0⟩

#guard spotReveal.id == "spot(example/reveal)" && spotReveal.parties == [.prover, .verifier]
#guard (level 4 2).coins == 100
#guard (Draw.sampleUnits (.subset 2) 4 first).toOption == some (#[0, 1], 100)
#guard (Draw.sampleUnits (.subset 2) 4 second).toOption.map (·.1) == some #[2, 3]
#guard (run trace).bit && refusals (run trace) == []
#guard (run trace).log.map (·.run) == #[[], [], [2], [2], []]
#guard (run trace).log.map (·.bytes.size) == #[4 * DIGEST, 100, 2 * BLOCK, 1, 1]
#guard ((run trace (coins := first)).log.map (·.bytes))[2]? == some (trace.extract 0 8)
#guard ((run trace (coins := second)).log.map (·.bytes))[2]? == some (trace.extract 8 16)
-- an incorrect block is the verifier's refusal where the coins sample it, and no other block's
#guard (run incorrect (coins := first)).bit
#guard refusals (run incorrect (coins := second)) == [([2], .verifier, REVEAL_BLOCK), ([], .verifier, REJECTED)]
-- a prover that commits to one trace and opens another
#guard refusals (run trace (committed := incorrect) (coins := second))
  == [([2], .verifier, REVEAL_DIGEST), ([], .verifier, REJECTED)]
-- coins of which every word is past the last multiple of the population give no sample
#guard refusals (run trace (coins := some ⟨Array.replicate 100 255⟩))
  == [([], .verifier, sampleRefusal Draw.RAN_OUT)]
#guard refusals (run ⟨#[1, 2, 3]⟩) == [([], .verifier, Core.sizeRefusal 0 0 (4 * DIGEST))]
-- no level is refused by name before any message, as main refuses it (`levels-not-positive`)
#guard refusals (spotReveal.honest { levels := [], inner := () } () (Party.given trace) (device trace) 32)
  == [([], .verifier, levelsRefusal 0)]
#guard (levelsRefusal 0).startsWith "levels-not-positive:"

/-! More than one level is refused by name before any message. The order at two levels is written: the second
level's units are sampled among the first's. -/

def two : Params Unit := { levels := [level 4 2, level 2 1], inner := () }

/-- `spotReveal` with its order at every count of levels. -/
def unrefused : Spec where
  id := "example/unrefused"
  Params := Params Unit
  Statement := Unit
  Input := ByteArray
  parties := spotReveal.parties
  order pp x := levelsOrder reveal digests blocks spotReveal.parties pp.inner x pp.levels #[]

def twoRun (held : ByteArray) (coins : ByteArray) : Run :=
  unrefused.honest two () (Party.given held) (device held (some coins)) 32

#guard refusals (spotReveal.honest two () (Party.given trace) (device trace) 32)
  == [([], .verifier, Levels.TWO_LEVELS_REFUSED)]
#guard (spotReveal.honest two () (Party.given trace) (device trace) 32).log.size == 1
#guard levelsRefusal 2 == Levels.TWO_LEVELS_REFUSED && levelsRefusal 3 != Levels.TWO_LEVELS_REFUSED
#guard (twoRun trace second).bit
#guard (twoRun trace second).log.map (·.bytes.size) == #[4 * DIGEST, 100, 2 * DIGEST, (level 2 1).coins, BLOCK, 1, 1]
#guard ((twoRun trace second).log.map (·.bytes))[4]? == some (trace.extract 8 12)
#guard refusals (twoRun incorrect second) == [([4], .verifier, REVEAL_BLOCK), ([], .verifier, REJECTED)]

/-! Among three parties the order reads no message of the prover's to the other two, so SPOT over a spec with an
attester is the verifier's refusal. -/

#guard refusals ((spec audit (fun (_ : Unit) _ => #[]) (fun (w : ByteArray) _ => w)).honest
    { levels := [level 4 2], inner := { challenges := 1, block := 2, deadline := 5 } } () (Party.given trace)
    (device trace) 32) == [([], .verifier, UNREAD)]

/-! SPOT over the toy under recursion (`Core.Rec.spec`): the sampled blocks come after the verifier's last coins, so
the verifier holds nothing where it held them and only the outer prover is given them, and the run's bit is that of the
toy outer argument system's run. -/

def spotRec : Spec := spec (recOf reveal) digests blocks

/-- A run of `spotRec` at one level, where the prover's input is `held` and its device commits to `committed`. -/
def recRun (held : ByteArray) (committed : ByteArray := held) (coins : Option ByteArray := none) : Run :=
  spotRec.honest { levels := [level 4 2], inner := ((), MOST) } () (Party.given held) (device committed coins) 64

#guard spotRec.id == "spot(rec(example/reveal,example/sha512,example/shown))"
#guard (recRun trace).bit && refusals (recRun trace) == []
#guard (recRun trace).log.map (·.run) == #[[], [], [2], [2, 1], [2, 1], [2], []]
#guard ((recRun trace).log.filter fun e => e.run == [2] && e.sender == .prover).map (·.receivers) == #[[]]
#guard (recRun incorrect (coins := first)).bit
#guard refusals (recRun incorrect (coins := second))
  == [([2, 1], .verifier, REVEAL_BLOCK), ([2], .verifier, Core.Rec.OUTER), ([], .verifier, REJECTED)]
#guard refusals (recRun trace (committed := incorrect) (coins := second))
  == [([2, 1], .verifier, REVEAL_DIGEST), ([2], .verifier, Core.Rec.OUTER), ([], .verifier, REJECTED)]

/-! Recursion over SPOT over the toy: a level's commitment, before the verifier's coins, reaches the verifier as a
commitment; the sampled blocks, after the toy's last coins, reach no one; and SPOT's run and the toy's each end with a
run of the toy outer argument system. -/

def recSpot : Spec := recOf spotReveal

/-- The most bytes the toy outer argument system's prover sends: a level's commitment is among the openings. -/
def SHOWN : Nat := 1024

def spotRun (held : ByteArray) (committed : ByteArray := held) (coins : Option ByteArray := none) : Run :=
  recSpot.honest (one, SHOWN) () (Party.given held) (device committed coins) 64

#guard recSpot.id == "rec(spot(example/reveal),example/sha512,example/shown)"
#guard (spotRun trace).bit && refusals (spotRun trace) == []
#guard (spotRun trace).log.map (·.run) == #[[], [], [], [], [4], [4, 1], [4, 1], [4], [5], [5], []]
-- in SPOT's run the verifier is sent a commitment where it was sent the level's commitment, and in the toy's nothing
-- where it was sent the blocks
#guard ((spotRun trace).log.filter fun e => e.run.length < 2 && e.run != [5] && e.sender == .prover
    && e.receivers.contains .verifier).map (·.bytes.size) == #[64]
#guard ((spotRun trace).log.filter fun e => e.run == [4] && e.sender == .prover).map (·.receivers) == #[[]]
#guard (spotRun incorrect (coins := first)).bit
#guard refusals (spotRun incorrect (coins := second))
  == [([4, 1], .verifier, REVEAL_BLOCK), ([4], .verifier, Core.Rec.OUTER), ([], .verifier, Core.Rec.INNER)]
#guard refusals (spotRun trace (committed := incorrect) (coins := second))
  == [([4, 1], .verifier, REVEAL_DIGEST), ([4], .verifier, Core.Rec.OUTER), ([], .verifier, Core.Rec.INNER)]

def AGAIN : String := "again: the prover did not send the statement"

/-- A toy argument system whose statement the prover sends: its input. -/
def again : Spec where
  id := "example/again"
  Params := Unit
  Statement := ByteArray
  Input := ByteArray
  parties := [.prover, .verifier]
  order _ c :=
    .round { sender := .prover, receivers := [.verifier], size := c.size, compute := fun view => pure view.given }
      fun said =>
    .last fun _ => if said == some c then pure () else throw AGAIN

/-- SPOT over `again`: the statement is the last level's commitment, and so is the prover's input. -/
def spotAgain : Spec :=
  spec again (fun (_ : Unit) left => (left.back?.map (·.commitment)).getD .empty)
    (fun (_ : ByteArray) left => (left.back?.map (·.commitment)).getD .empty)

#guard (spotAgain.honest one () (Party.given trace) (device trace) 32).bit
-- under recursion the order goes on at zeros where the commitment was, and the prover's input is its own commitment
#guard ((recOf spotAgain).honest (one, SHOWN) () (Party.given trace) (device trace) 64).bit

def hostedRevealed : Hosted :=
  { spec := reveal, params := fun _ => pure (), statement := fun _ => pure #[], input := pure }

/-- SPOT over `reveal` with its texts: no statement, and the prover's input is the trace's bytes. -/
def hostedReveal : Hosted := hosted hostedRevealed digests blocks (fun _ => pure ()) pure

/-- SPOT over `reveal` under recursion, with the same texts. -/
def hostedRec : Hosted := hosted (Core.SpecExample.hostedRec hostedRevealed) digests blocks (fun _ => pure ()) pure

def HOSTED : List Hosted := [hostedReveal, hostedRec]

#guard HOSTED.map (·.spec.id) == ["spot(example/reveal)", spotRec.id]
#guard ((hostedReveal.params (Json.mkObj [("inner", .null), ("levels", .arr #[Json.mkObj [("commitment", 256),
    ("population", 4), ("design", Json.mkObj [("law", "subset"), ("k", 2)])]])])).toOption.map fun pp =>
  pp.levels.map (·.coins)) == some [100]

end Spot.Test.RunSpec
