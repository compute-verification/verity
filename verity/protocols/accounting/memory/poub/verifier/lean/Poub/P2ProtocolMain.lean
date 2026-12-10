module

public import Poub.P2RunSpec

/-! `poub-p2-protocol`: the core protocol command line (`Core.Protocol.main`) of
`Poub.P2Protocol.protocol`, `verity/remote-bandwidth/p2/v0`, a PoUB session over PoUS's P2 store. `id` prints
the protocol id; `check PARAMS COMMITMENT EVIDENCE` reads three files and prints the outcome's canonical JSON line;
`serve` reads one case a line on standard input, `{"commitment": hex, "evidence": hex, "params": JSON}`, and prints one
outcome line for each. A case's params name the memory challenger's session id and trusted keys, and its evidence
holds the challenger's close of its log, checked before the log is replayed. An accepted session's outcome publishes
`eps`, `q_bytes` and `span_ns`. `p2_case.py` writes its
cases and runs `serve` on one (`judged`), and `tests/test_p2_case.py` holds its answers to each session's own. After
`spec`, the session's run as a spec (`P2RunSpec.spec`), as the runtime asks for it (`Core.Hosted.main`: `ids`,
`serve`). -/

@[expose] public section

open Poub in
def main (args : List String) : IO UInt32 :=
  match args with
  | "spec" :: rest =>
    Core.Hosted.main [(P2RunSpec.hosted P2Protocol.protocol).asAdaptive fun _ => Core.Hosted.MESSAGE] rest
  | _ => P2Protocol.protocol.main args
