module

public import PousVerifier.RunSpec

/-! `pous-run-protocol`: the run's core protocol command line (`Core.Protocol.main`: `id`, `check`, `serve`), under S1's
LMS, and after `spec` the run's spec (`RunSpec.spec`) as the runtime asks for it (`Core.Hosted.main`: `ids`, `serve`);
after `--test`, the same under the test signers' schemes. -/

@[expose] public section

open PousVerifier in
def main (args : List String) : IO UInt32 :=
  match args with
  | "--test" :: "spec" :: rest =>
    Core.Hosted.main [(RunSpec.hosted RunProtocol.testProtocol).asAdaptive fun _ => Core.Hosted.MESSAGE] rest
  | "--test" :: rest => RunProtocol.testProtocol.main rest
  | "spec" :: rest => Core.Hosted.main [(RunSpec.hosted RunProtocol.protocol).asAdaptive fun _ => Core.Hosted.MESSAGE] rest
  | _ => RunProtocol.protocol.main args
