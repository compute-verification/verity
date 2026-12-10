module

public import NetworkVerifier.RunSpec

/-! The `network-period` executable: `Core.Protocol.main` of `NetworkVerifier.Period.protocol`, audited under `NetworkVerifier`,
and after `spec` the run over one monitoring period as a spec (`RunSpec.spec`) as the runtime asks for it
(`Core.Hosted.main`: `ids`, `serve`). -/

@[expose] public section

def main (args : List String) : IO UInt32 :=
  match args with
  | "spec" :: rest => Core.Hosted.main [NetworkVerifier.RunSpec.hosted.asAdaptive fun _ => Core.Hosted.MESSAGE] rest
  | _ => NetworkVerifier.Period.protocol.main args
