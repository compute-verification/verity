import Proofs.Constructions.FlockTyped.Example.MaskedRun

/-! Run both repetitions with a fixed test tape, the deployed hashes and
the existing masked verifier. The smaller size exercises the code only. -/
def main (args : List String) : IO Unit := do
  let m := if args.contains "--masked-large" then 25 else 22
  match ← Constructions.FlockTyped.Example.runMasked m 1536 with
  | none => throw (IO.userError "masked prover stopped")
  | some false => throw (IO.userError "masked verifier rejected")
  | some true => IO.println "Masked Flock accepted."
