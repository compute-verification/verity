module

public import VStarRecursive.FlockRun

/-! `flock-run`: after `spec`, Flock's run as a spec (`VStar.FlockRun.spec`) as the runtime asks for it
(`Core.Hosted.main`: `ids`, `serve`). `statement TAGS CIRCUIT PUBLIC PARTITION PROGRAM [TABLE...]` prints the run's
statement of those files under the tags `TAGS` (`statementOf`), a lookup table named by its file's name. -/

@[expose] public section

open VStar.FlockRun in
def main (args : List String) : IO UInt32 := do
  match args with
  | "spec" :: rest => Core.Hosted.main [hosted] rest
  | "statement" :: tags :: paths =>
    let names := ["circuit", "public", "partition", "program"]
    let files ← (List.range paths.length).zip paths |>.toArray.mapM fun (i, p) => do
      let name : String := (names[i]?).getD ((System.FilePath.mk p).fileName.getD p)
      pure (name, ← IO.FS.readBinFile p)
    match statementOf ⟨tags, 1⟩ files with
    | .ok x => IO.println (← IO.ofExcept (Flock.canon x.toJson)) *> pure 0
    | .error e => IO.eprintln e *> pure 1
  | _ => IO.eprintln "usage: spec (ids | serve) | statement TAGS CIRCUIT PUBLIC PARTITION PROGRAM [TABLE...]" *> pure 64
