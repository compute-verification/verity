module

public import Spot.Test.RunSpec

/-!
The command line that hosts SPOT over the toy argument system of `Spot.Test.RunSpec`.
-/

@[expose] public section

def main (args : List String) : IO UInt32 := Core.Hosted.main Spot.Test.RunSpec.HOSTED args
