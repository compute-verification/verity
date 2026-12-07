module

public import CoreProtocol.Cli
public import CoreProtocol.Example

@[expose] public section

open Core Example in
def main (args : List String) : IO UInt32 :=
  match args with
  | "spec" :: rest => Hosted.main [protocol.hosted, sampled.hosted, liveHosted] rest
  | _ => protocol.main args
