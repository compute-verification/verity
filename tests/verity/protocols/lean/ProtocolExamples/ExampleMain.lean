module

public import CoreProtocol.Cli
public import ProtocolExamples.Example

@[expose] public section

open Core Example in
def main (args : List String) : IO UInt32 :=
  match args with
  | "spec" :: rest =>
    Hosted.main [protocol.hosted.asAdaptive fun _ => Hosted.MESSAGE, sampled.hosted.asAdaptive fun _ => Hosted.MESSAGE,
      liveHosted] rest
  | _ => protocol.main args
