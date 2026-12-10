module

public import CoreProtocol.Cli
public import CoreOnsite
public import CoreOnsiteComposition

@[expose] public section

/-- `onsite`: `Core.Onsite.protocol` on the core protocol command line, and after `spec` onsite as a spec,
`Core.Onsite.list`, and its memory accounting alone, `Core.Onsite.memory`. -/
def main : List String → IO UInt32
  | "spec" :: rest => Core.Hosted.main [Core.Onsite.list, Core.Onsite.memory] rest
  | args => Core.Onsite.protocol.main args
