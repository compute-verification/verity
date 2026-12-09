module

public import VStarRecursive.SpotFlockRun
public import VStarRecursive.SpotFlockPlainRun
public import VStarRecursive.SampledRun
public import VStarRecursive.FlockPlainInner
public import VStarRecursive.InnerFold
public import VStarRecursive.PartVerdict
public import VStarRecursive.RecOuter

/-! `flock-run`: after `spec`, Flock's run as a spec (`VStar.FlockRun.spec`), SPOT over it (`VStar.SpotFlockRun.spec`), the
two with the verifier's device's coin tree (`deviceSpec`),
Flock's plain run (`VStar.FlockPlainRun.spec`) and on the device's coin tree (`deviceSpec`), SPOT over it (`VStar.SpotFlockPlainRun.spec`) and each of the two under
recursion (`recSpec`: the plain run's with `main`'s row commitment, SPOT's with the toys), the plain run on the device's
coin tree under recursion with the outer spec that proves V*'s parts (`VStar.RecOuter.recSpec`), and SPOT's run whose last round is SPOT's check (`VStar.Recursive.SampledRun.spec`),
as the runtime asks for them (`Core.Hosted.main`: `ids`, `serve`).
`statement TAGS CIRCUIT PUBLIC PARTITION PROGRAM [TABLE...]` prints Flock's run's statement of those files under the tags
`TAGS` at the sample of every unit (`fullStatement`), which `verify`'s refusals require (`ProvedScope.sampleDesign`), a
lookup table named by its file's name, and `plain-statement` the plain run's; `plain-frames TAGS STATEMENT REQUESTS
FILES...` cuts the plain run's requests in `REQUESTS` (each its `u32le` length, then its frame) into their rows and builds
them back (`FlockPlainRun.rebuilt`); `plain-inner TAGS CHUNK STATEMENT HELD FILES...` reads the inner bytes of a plain run on the
device's tree from the messages its verifier held in `HELD` (each its place's, framed so) as the recursive audit's readers
read them (`plainInner`); `plain-transcript TAGS CHUNK STATEMENT OPENED COINS FILES...` writes the challenger's
record of such a run from the prover's openings and each request's coins (`plainTranscript`); `inner-fold STATEMENT
POINTS FILES...` prints the inner statement's fold at `rec_vstage.points`' points (`VStar.InnerFold.ofFiles`); `statements FILES...`
prints V*'s statements at the verifier's inner shape of the files, each its name and directory (`RecVStar.statements`);
`row-commit PAIRS` prints the commitment (`FlockPlainFrames.rowCom`) of each
message under its salt in `PAIRS` (each framed so, the message then its salt), `null` for one it refuses; `spot-statement TAGS K FILES...`
prints SPOT's at a level of `K` units (`SpotFlockRun.statementOf`), and `spot-plain-statement` SPOT's over the plain
run; `units K POPULATION HEX` prints the units a `subset K`
level samples of `POPULATION` from the coins `HEX` (`Spot.Draw.sampleUnits`). -/

@[expose] public section

def readFiles (paths : List String) : IO (Array (String × ByteArray)) := do
  let names := ["circuit", "public", "partition", "program"]
  (List.range paths.length).zip paths |>.toArray.mapM fun (i, p) => do
    let name : String := (names[i]?).getD ((System.FilePath.mk p).fileName.getD p)
    pure (name, ← IO.FS.readBinFile p)

/-- The statement of the files `files` under the setup `setup` at the sample of every unit of its population. -/
def fullStatement (setup : VStar.FlockRun.SetupOf) (pp : VStar.FlockRun.Params) (files : Array (String × ByteArray)) :
    Flock.V VStar.FlockRun.Statement := do
  let population := (← VStar.FlockRun.setupBy setup pp files none).2.n
  VStar.FlockRun.statementBy setup pp files (some (VStar.SpotFlockRun.sampleOf population (Array.range population)))

/-- The frames of `b`, each its `u32le` length, then its bytes. -/
def framed (b : ByteArray) : Array ByteArray := Id.run do
  let mut out := #[]
  let mut at_ := 0
  for _ in [0:b.size] do
    if at_ + 4 > b.size then break
    let n := (Flock.u32OfLE b at_).toNat
    out := out.push (b.extract (at_ + 4) (at_ + 4 + n))
    at_ := at_ + 4 + n
  return out

/-- **The inner bytes of a plain run on the device's tree** (`VStar.FlockPlainInner.ofSteps`) from the messages its
verifier held, `held` (empty where it holds none), read as the recursive audit's every part reads them: the inner run's
record by `RecCoins.Inner.load` and the challenger's record by `RecSetup.commits` and `RecVStar.innerLink` at the verifier's
inner shape (`VStar.Recursive.shapeOf`); each rep's count of commit strings and the link points' count. -/
def plainInner (pp : VStar.FlockPlainRun.Params) (x : VStar.FlockRun.Statement) (held : Array ByteArray)
    (circuit pub partitionB program : ByteArray) : Flock.V Lean.Json := do
  let some d := x.sample | throw "the statement has no sample"
  let some pt := String.fromUTF8? partitionB | throw "the partition is not UTF-8"
  let partition ← Flock.JsonParse.parse pt
  let (spec, st) ← VStar.FlockPlainInner.innerSetup circuit pub partition (some program) d
  let last := (VStar.FlockPlainRun.placesBy .device pp x).last
  let way := (Array.range (max last held.size)).toList.map fun i =>
    if (held[i]?.getD .empty).isEmpty then Core.Rec.Step.unread else .read held[i]!
  let (tt, record) ← VStar.FlockPlainInner.ofSteps pp x spec st way
  let _ ← Flock.RecCoins.Inner.load "inner" { circuit, pub, partition, record, program := some program }
  let shape ← VStar.Recursive.shapeOf circuit pub partition program
  let cs ← Flock.RecSetup.commits (some shape) (pure tt) (pure none)
    (do Flock.RecSetup.metaBound (← VStar.Recursive.metaOf circuit)) record
  let link ← Flock.RecVStar.innerLink (← Flock.JsonParse.parse tt) record
  pure (Lean.Json.mkObj [("commits", Lean.toJson (cs.reps.map (·.size))), ("link_points", Lean.toJson link.points.size)])

/-- **The challenger's live-coin part's record of a plain run on the device's tree**, as the prover builds it from what
it holds: the openings of its commitments, `opened` (a message and its salt each, in the run's order), and each
request's coins, `coins` (`VStar.FlockPlainInner.transcriptBy`); the verifier builds the same from what it holds. -/
def plainTranscript (pp : VStar.FlockPlainRun.Params) (x : VStar.FlockRun.Statement) (opened coins : Array ByteArray)
    (circuit pub partitionB program : ByteArray) : Flock.V String := do
  let some d := x.sample | throw "the statement has no sample"
  let some pt := String.fromUTF8? partitionB | throw "the partition is not UTF-8"
  let (spec, _) ← VStar.FlockPlainInner.innerSetup circuit pub (← Flock.JsonParse.parse pt) (some program) d
  let openings := (List.range (opened.size / 2)).map fun i => (opened[2 * i]!, opened[2 * i + 1]!)
  VStar.FlockPlainInner.transcriptBy pp x spec (VStar.FlockPlainInner.committedRows pp x openings)
    fun i => pure (coins[i]?.getD .empty)

def printed (x : Flock.V Lean.Json) : IO UInt32 :=
  match x with
  | .ok j => do IO.println (← IO.ofExcept (Flock.canon j)); pure 0
  | .error e => do IO.eprintln e; pure 1

open VStar in
def main (args : List String) : IO UInt32 := do
  match args with
  | "spec" :: rest =>
    Core.Hosted.main ([FlockRun.hosted, SpotFlockRun.hosted, FlockRun.deviceHosted, SpotFlockRun.deviceHosted,
      FlockPlainRun.hosted, FlockPlainRun.hostedRec, FlockPlainRun.deviceHosted, SpotFlockPlainRun.hosted, SpotFlockPlainRun.hostedRec,
      VStar.Recursive.SampledRun.hosted, VStar.RecOuter.hostedRec].map fun h => h.asAdaptive fun _ => Core.Hosted.MESSAGE) rest
  | "statement" :: tags :: paths =>
    printed ((fullStatement FlockRun.zkSetup ⟨tags, 1⟩ (← readFiles paths)).map (·.toJson))
  | "plain-statement" :: tags :: paths =>
    printed ((fullStatement FlockPlainRun.plainSetup ⟨tags, 1⟩ (← readFiles paths)).map (·.toJson))
  | "spot-statement" :: tags :: k :: paths =>
    match k.toNat? with
    | some k => printed ((SpotFlockRun.statementOf ⟨tags, 1⟩ (← readFiles paths) k).map (·.toJson))
    | none => IO.eprintln s!"K: {k} is not a number" *> pure 64
  | "spot-plain-statement" :: tags :: k :: paths =>
    match k.toNat? with
    | some k => printed ((SpotFlockPlainRun.statementOf ⟨tags, 1⟩ (← readFiles paths) k).map (·.toJson))
    | none => IO.eprintln s!"K: {k} is not a number" *> pure 64
  | "plain-frames" :: tags :: statement :: requests :: paths =>
    let x ← IO.ofExcept ((Flock.JsonParse.parse (← IO.FS.readFile statement)).bind FlockRun.decodeStatement)
    let reqs := framed (← IO.FS.readBinFile requests)
    printed ((FlockPlainRun.rebuilt { tags, chunk := 1, proof := 0 } x (← readFiles paths) reqs).map
      fun (n, bad) => Lean.Json.mkObj [("requests", Lean.toJson n), ("not_rebuilt", Lean.toJson bad)])
  | "plain-inner" :: tags :: chunk :: statement :: held :: circuit :: pub :: partition :: program :: _ =>
    let x ← IO.ofExcept ((Flock.JsonParse.parse (← IO.FS.readFile statement)).bind FlockRun.decodeStatement)
    match chunk.toNat? with
    | some chunk =>
      printed (plainInner { tags, chunk, proof := 0 } x (framed (← IO.FS.readBinFile held)) (← IO.FS.readBinFile circuit)
        (← IO.FS.readBinFile pub) (← IO.FS.readBinFile partition) (← IO.FS.readBinFile program))
    | none => IO.eprintln s!"CHUNK: {chunk} is not a number" *> pure 64
  | ["plain-transcript", tags, chunk, statement, opened, coins, circuit, pub, partition, program] =>
    let x ← IO.ofExcept ((Flock.JsonParse.parse (← IO.FS.readFile statement)).bind FlockRun.decodeStatement)
    match chunk.toNat? with
    | some chunk =>
      match plainTranscript { tags, chunk, proof := 0 } x (framed (← IO.FS.readBinFile opened))
          (framed (← IO.FS.readBinFile coins)) (← IO.FS.readBinFile circuit) (← IO.FS.readBinFile pub)
          (← IO.FS.readBinFile partition) (← IO.FS.readBinFile program) with
      | .ok t => IO.print t *> pure 0
      | .error e => IO.eprintln e *> pure 1
    | none => IO.eprintln s!"CHUNK: {chunk} is not a number" *> pure 64
  | ["statements", circuit, pub, partition, program] =>
    let (circuitB, pubB, programB) := (← IO.FS.readBinFile circuit, ← IO.FS.readBinFile pub, ← IO.FS.readBinFile program)
    let part ← IO.FS.readFile partition
    printed (do
      let ss ← Flock.RecVStar.statements
        (← VStar.Recursive.shapeOf circuitB pubB (← Flock.JsonParse.parse part) programB)
      pure (Lean.toJson (ss.map fun s => Lean.Json.mkObj [("name", Lean.toJson s.name), ("dir", Lean.toJson s.dir)])))
  | ["inner-fold", statement, points, circuit, pub, partition, program] =>
    let x ← IO.ofExcept ((Flock.JsonParse.parse (← IO.FS.readFile statement)).bind FlockRun.decodeStatement)
    let (pts, part) := (← IO.FS.readFile points, ← IO.FS.readFile partition)
    let (circuitB, pubB, programB) := (← IO.FS.readBinFile circuit, ← IO.FS.readBinFile pub, ← IO.FS.readBinFile program)
    printed (do
      let some d := x.sample | throw "the statement has no sample"
      VStar.InnerFold.ofFiles circuitB pubB (← Flock.JsonParse.parse part) programB d (← Flock.JsonParse.parse pts))
  | ["row-commit", pairs] =>
    let b := framed (← IO.FS.readBinFile pairs)
    printed (pure (Lean.toJson ((List.range (b.size / 2)).map fun i =>
      if (FlockPlainFrames.rowCom.refusal b[2 * i]!).isSome then none
      else some (Flock.hexOf (FlockPlainFrames.rowCom.commit b[2 * i]! b[2 * i + 1]!)))))
  | ["units", k, population, hex] =>
    match k.toNat?, population.toNat?, Flock.unhex hex with
    | some k, some n, .ok src =>
      printed ((Spot.Draw.sampleUnits (.subset k) n src).map fun (u, _) => Lean.toJson u)
    | _, _, _ => IO.eprintln "units K POPULATION HEX" *> pure 64
  | _ => IO.eprintln ("usage: spec (ids | serve) | (statement | plain-statement) TAGS CIRCUIT PUBLIC PARTITION PROGRAM " ++
      "[TABLE...] | plain-frames TAGS STATEMENT REQUESTS CIRCUIT PUBLIC PARTITION PROGRAM [TABLE...] | " ++
      "plain-inner TAGS CHUNK STATEMENT HELD CIRCUIT PUBLIC PARTITION PROGRAM | " ++
      "plain-transcript TAGS CHUNK STATEMENT OPENED COINS CIRCUIT PUBLIC PARTITION PROGRAM | " ++
      "inner-fold STATEMENT POINTS CIRCUIT PUBLIC PARTITION PROGRAM | statements CIRCUIT PUBLIC PARTITION PROGRAM | " ++
      "row-commit PAIRS | " ++
      "(spot-statement | spot-plain-statement) TAGS K CIRCUIT PUBLIC PARTITION PROGRAM [TABLE...] | " ++
      "units K POPULATION HEX") *> pure 64
