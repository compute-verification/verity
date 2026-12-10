/-
SPOT over Flock's plain run as a spec: `Spot.RunSpec.spec` at `VStar.FlockPlainRun.spec`, with SPOT over Flock's run's
statement (`SpotFlockRun.Statement`).
-/
module

public import VStarRecursive.FlockPlainRun
public import VStarRecursive.SpotFlockRun
meta import VStarRecursive.FlockPlainRun
meta import VStarRecursive.SpotFlockRun

@[expose] public section

namespace VStar.SpotFlockPlainRun

open Flock

/-- SPOT's statement of the files `files` for a level of `k` units under the plain setup. -/
def statementOf : FlockRun.Params → Array (String × ByteArray) → Nat → V SpotFlockRun.Statement :=
  SpotFlockRun.statementBy FlockPlainRun.plainSetup

def spec : Core.Spec :=
  Spot.RunSpec.spec FlockPlainRun.spec SpotFlockRun.statement (fun (_ : Unit) _ => ()) SpotFlockRun.population

def hosted : Core.Hosted :=
  Spot.RunSpec.hosted FlockPlainRun.hosted SpotFlockRun.statement (fun (_ : Unit) _ => ())
    SpotFlockRun.decodeStatement (fun _ => pure ()) SpotFlockRun.population

#guard spec.id == s!"spot({FlockPlainRun.ID})" && spec.parties == [.prover, .verifier]

end VStar.SpotFlockPlainRun
