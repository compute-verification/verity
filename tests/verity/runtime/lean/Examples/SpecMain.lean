module

public import Examples.Rec

/-!
The command line that hosts the toy specs of `SpecExample` and of `RecExample`.
-/

@[expose] public section

def main (args : List String) : IO UInt32 := Core.Hosted.main (Core.SpecExample.HOSTED ++ Core.SpecExample.REC_HOSTED) args
