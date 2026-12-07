module

public import CoreProtocol.SpecExample

/-!
The command line that hosts the toy specs of `SpecExample`.
-/

@[expose] public section

def main (args : List String) : IO UInt32 := Core.Hosted.main Core.SpecExample.HOSTED args
