module

public import CoreProtocol.Cli
public import CoreOnsite

@[expose] public section

/-- `onsite`: `Core.Onsite.protocol` on the core protocol command line, and after `spec` onsite as a spec,
`Core.Onsite.list`. -/
def main : List String → IO UInt32
  | "spec" :: rest => Core.Hosted.main [Core.Onsite.list] rest
  | args => Core.Onsite.protocol.main args
