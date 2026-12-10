module

public import Examples.Rec
public import VStarRecursive.FlockPlainRun
public import VStarRecursive.SpotFlockPlainRun
meta import Examples.Rec
meta import VStarRecursive.FlockPlainRun
meta import VStarRecursive.SpotFlockPlainRun

/-!
Flock's plain run and SPOT over it under recursion with the toy outer argument system, with their guards.
`flock-rec-example` hosts both.
-/

@[expose] public section

namespace VStar.FlockPlainRun

open Core (Spec Hosted)

/-- The plain run under recursion with `main`'s row commitment (`FlockPlainFrames.rowCom`) and the toy outer argument
system. -/
def recSpec : Spec := Core.Rec.spec spec FlockPlainFrames.rowCom Core.SpecExample.shown (fun _ _ claim => claim) id

def hostedRec : Hosted :=
  Core.Rec.hosted hosted FlockPlainFrames.rowCom Core.SpecExample.shown (fun j => Flock.J.asNat j "shown")
    (fun _ _ claim => claim) id

#guard recSpec.id == s!"rec({ID},hm96-sha512/row/v1,example/shown)" && recSpec.parties == [.prover, .verifier]

end VStar.FlockPlainRun

namespace VStar.SpotFlockPlainRun

def recSpec : Core.Spec := Core.SpecExample.recOf spec

def hostedRec : Core.Hosted := Core.SpecExample.hostedRec hosted

#guard recSpec.id == s!"rec(spot({FlockPlainRun.ID}),example/sha512,example/shown)" &&
  recSpec.parties == [.prover, .verifier]

end VStar.SpotFlockPlainRun
