module

public import Examples.FlockRec

/-!
The command line that hosts Flock's plain run and SPOT over it under recursion with the toy outer argument system
(`VStar.FlockPlainRun.hostedRec`, `VStar.SpotFlockPlainRun.hostedRec`), each with its statement said in the run.
-/

@[expose] public section

def main (args : List String) : IO UInt32 :=
  Core.Hosted.main ([VStar.FlockPlainRun.hostedRec, VStar.SpotFlockPlainRun.hostedRec].map fun h =>
    h.asAdaptive fun _ => Core.Hosted.MESSAGE) args
