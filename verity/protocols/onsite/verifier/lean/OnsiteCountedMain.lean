module

public import CoreProtocol.Cli
public import CoreOnsiteComposition

@[expose] public section

/-- `onsite-counted`: `Core.Onsite.counted` on the core protocol command line, and after `spec` the same as a spec,
`Core.Onsite.countedList`. -/
def main : List String → IO UInt32
  | "spec" :: rest => Core.Hosted.main [Core.Onsite.countedList] rest
  | args => Core.Onsite.counted.main args
