module

public import CoreProtocol.SpecExample

@[expose] public section

def main (args : List String) : IO UInt32 := Core.Hosted.main Core.Example.HOSTED args
