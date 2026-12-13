module

public import PousVerifier.SetupSpec

/-! `pous-setup`: the setup protocol's command line (`Core.Protocol.main`: `id`, `check`, `serve`), and after `spec`
the setup's spec (`SetupSpec.spec`) as the runtime asks for it (`Core.Hosted.main`: `ids`, `serve`). -/

@[expose] public section

open PousVerifier in
def main (args : List String) : IO UInt32 :=
  match args with
  | "spec" :: rest => Core.Hosted.main [SetupSpec.hosted] rest
  | _ => SetupProtocol.protocol.main args
