module

public import VStarRecursive.SpotFlockRun
public import VStarRecursive.SpotFlockPlainRun
public import VStarRecursive.SampledRun

/-! `flock-run`: after `spec`, Flock's run as a spec (`VStar.FlockRun.spec`), SPOT over it (`VStar.SpotFlockRun.spec`), the
two with the verifier's device's coin tree (`deviceSpec`),
Flock's plain run (`VStar.FlockPlainRun.spec`), SPOT over it (`VStar.SpotFlockPlainRun.spec`) and each of the two under
recursion (`recSpec`: the plain run's with `main`'s row commitment, SPOT's with the toys), and SPOT's run whose last round is SPOT's check (`VStar.Recursive.SampledRun.spec`),
as the runtime asks for them (`Core.Hosted.main`: `ids`, `serve`).
`statement TAGS CIRCUIT PUBLIC PARTITION PROGRAM [TABLE...]` prints Flock's run's statement of those files under the tags
`TAGS` at the sample of every unit (`fullStatement`), which `verify`'s refusals require (`ProvedScope.sampleDesign`), a
lookup table named by its file's name, and `plain-statement` the plain run's; `plain-frames TAGS STATEMENT REQUESTS
FILES...` cuts the plain run's requests in `REQUESTS` (each its `u32le` length, then its frame) into their rows and builds
them back (`FlockPlainRun.rebuilt`); `row-commit PAIRS` prints the commitment (`FlockPlainFrames.rowCom`) of each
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

def printed (x : Flock.V Lean.Json) : IO UInt32 :=
  match x with
  | .ok j => do IO.println (← IO.ofExcept (Flock.canon j)); pure 0
  | .error e => do IO.eprintln e; pure 1

open VStar in
def main (args : List String) : IO UInt32 := do
  match args with
  | "spec" :: rest =>
    Core.Hosted.main [FlockRun.hosted, SpotFlockRun.hosted, FlockRun.deviceHosted, SpotFlockRun.deviceHosted,
      FlockPlainRun.hosted, FlockPlainRun.hostedRec, SpotFlockPlainRun.hosted, SpotFlockPlainRun.hostedRec,
      VStar.Recursive.SampledRun.hosted] rest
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
      "[TABLE...] | plain-frames TAGS STATEMENT REQUESTS CIRCUIT PUBLIC PARTITION PROGRAM [TABLE...] | row-commit PAIRS | " ++
      "(spot-statement | spot-plain-statement) TAGS K CIRCUIT PUBLIC PARTITION PROGRAM [TABLE...] | " ++
      "units K POPULATION HEX") *> pure 64
