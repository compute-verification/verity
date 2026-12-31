import evidence.Constructions.FlockTyped.Hash
import Proofs.Constructions.FlockTyped.Example.MaskedRun

/-! Run both repetitions with a fixed test tape, the deployed hashes and
either native or reloaded path checks for every level and the pads. The smaller size exercises the code only. -/
open Constructions.FlockTyped Constructions.FlockTyped.Deployed

def main (args : List String) : IO Unit := do
  let m := if args.contains "--masked-large" then 25 else 22
  let S := constraints Example.toy Example.statement m
  let levels := (hiddenSchedule S.m).zipIdx.map fun (lv,i) =>
    (lv.cap, lv.d, 2^lv.lanes + if i = 0 then extraLanes else 0)
  let check ← if args.contains "--masked-circuit" then do
      let some verify := FlockTest.Hash.loadPaths ((0, innerDepth (padCount S), 2) :: levels)
        | throw (.userError "could not load masked path programs")
      pure (fun cap c d w i row salt path =>
        verify (cap.map Subtype.val) c d w i row salt (path.map Subtype.val) : CheckPath (ByteDigest 64))
    else pure nativePath
  match ← Example.runMasked m check with
  | none => throw (IO.userError "masked prover stopped")
  | some false => throw (IO.userError "masked verifier rejected")
  | some true => IO.println "Masked Flock accepted."
