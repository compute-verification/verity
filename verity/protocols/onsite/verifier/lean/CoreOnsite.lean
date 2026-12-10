/-
Onsite Verity, remote Verity's accounting with the verifier's hardware at the site, so that it also accounts for
space, bandwidth and communication, is a list of specs: `Core.Onsite.list` (`verity/onsite/v1`), whose entries
(`entries`) are communication by the network attester over the period (`communication`, `verity/certifier/v0`: the
period's link-execution phases certified and proved, and the bound `K` on what left the site), the inference-only
policy (`Core.Remote.V1.policyOf`, `verity/inference-only/v0`, its check on a case made before the run), space by
PoUS's run (`space`), work by Pearl+'s run (`Core.Remote.V1.workOf`, `verity/pouw/pearl-plus/v1`), as remote's list
has it, bandwidth by PoUB's P2 session on PoUS's store (`bandwidth`, `verity/remote-bandwidth/p2/v0`), integrity by
SPOT (`Core.Remote.V1.sampledOf`, `verity/sampled-proofs/v1`) and the wipe by the memory attester's streamed-label wipe
of the period (`wiped`, `verity/wipe/v0`). The prover says the statement once, the verifier sends it to every party,
and then there is one run of each entry on it. The policy and SPOT commit to one record (`tied`); PoUS and PoUB must be
on one store (`store`), Pearl+'s run must name that record, and the policy's record must be chained right after the
window record W Pearl+'s check holds the run's passes to: remote's ties (`Core.Remote.V1.run`,
`Core.Remote.V1.executionPhase`). `memory` is onsite's memory accounting alone: the runs of `space`, `bandwidth` and
`wiped`.

A stated exception: the policy's v0 publishes the declared division and each inference block's profile (its gates and
fresh-input bits) in the clear. Onsite composes it for one run of record only, as an exception to
everything-zero-knowledge, and v1's private form (the division committed under hiding leaves, compliance proved, a
padded profile) replaces it.

The older composition of the same subprotocols, `tiedSameB` over their checks, is `CoreOnsiteComposition`.
-/
module

public import CoreComposition.List
public import CoreComposition.Tie
public import CoreRemote
public import MemoryAttester.WipeProtocol
public import MemoryAttester.WipeSpec
public import InferenceOnlyVerifier.Protocol
public import NetworkVerifier.Period
public import NetworkVerifier.RunSpec
public import PousVerifier.RunProtocol
public import PousVerifier.RunSpec
public import Poub.P2Protocol
public import Poub.P2RunSpec
public import VStarRecursive.Sampled
meta import CoreComposition.List
meta import CoreComposition.Tie
meta import CoreRemote
meta import MemoryAttester.WipeProtocol
meta import MemoryAttester.WipeSpec
meta import InferenceOnlyVerifier.Protocol
meta import NetworkVerifier.Period
meta import NetworkVerifier.RunSpec
meta import PousVerifier.RunProtocol
meta import PousVerifier.RunSpec
meta import Poub.P2Protocol
meta import Poub.P2RunSpec
meta import VStarRecursive.Sampled

@[expose] public section

namespace Core.Onsite

open Composition

/-- The subprotocols that must commit to one record: the policy and SPOT. -/
def tied : List String := [InferenceOnlyVerifier.Protocol.protocolId, VStar.Recursive.Sampled.protocol.id]

/-- PoUS and PoUB on one store: the root of `C*` PoUS's setup published (its commitment's `root`)
and the store the P2 session audits, the root its registration names (its commitment's `reg.root`, the case's
`store_root`), each read by its own decoder. -/
def store : Tie :=
  ⟨"store",
    [(PousVerifier.RunProtocol.protocol.id,
        fun k => (PousVerifier.RunProtocol.decodeCommitment k.commitment).toOption.map ([·.root])),
      (Poub.P2Protocol.protocol.id,
        fun k => (Poub.P2Protocol.decodeCommitment k.commitment).toOption.map ([·.held.reg.root]))]⟩

/-- Onsite's ties: PoUS and PoUB on one store, and remote v1's, Pearl+'s run on the policy's record
(`Core.Remote.V1.run`) and the policy's record chained right after the window record W Pearl+ holds the run's passes
to (`Core.Remote.V1.executionPhase`). -/
def ties : List Tie := [store, Core.Remote.V1.run, Core.Remote.V1.executionPhase]

/-- Space's entry: PoUS's run by its own rounds, among the prover, the memory attester and the verifier. -/
def space : Composition.Entry :=
  .ofRun tied ties PousVerifier.RunProtocol.protocol (PousVerifier.RunSpec.hosted PousVerifier.RunProtocol.protocol)
    id PousVerifier.RunSpec.case

/-- What PoUB's parameters take from the list's statement, each key with its name there: the session's registration
file with its plan, and the store's root, which is the statement's value `store`. -/
def bandwidthTakes : List (String × String) := [("registration", "bandwidth_registration"), ("store_root", "store")]

/-- Bandwidth's entry: PoUB's P2 run by its own rounds, among the same three, its parameters taking `bandwidthTakes`
from the statement. -/
def bandwidth : Composition.Entry :=
  { Composition.Entry.ofRun tied ties Poub.P2Protocol.protocol (Poub.P2RunSpec.hosted Poub.P2Protocol.protocol) id
      Poub.P2RunSpec.case with takes := bandwidthTakes }

/-- The wipe's entry: its run by its own rounds, among the same three. -/
def wiped : Composition.Entry :=
  .ofRun tied ties MemoryAttester.WipeProtocol.protocol
    (MemoryAttester.WipeSpec.hosted MemoryAttester.WipeProtocol.protocol) id MemoryAttester.WipeSpec.case

/-- What network attestation's parameters take from the list's statement, each key with its name there: the compute
audits, the class circuit's digest, and the scan with its registered Program's digest. -/
def communicationTakes : List (String × String) :=
  [("audits", "audits"), ("circuit", "circuit"), ("program", "scan_program"), ("scan", "scan")]

/-- Communication's entry: network attestation's run over the monitoring period by its own rounds, among the prover,
the network attester and the verifier, its parameters taking `communicationTakes` from the statement. -/
def communication : Composition.Entry :=
  { Composition.Entry.ofRun tied ties NetworkVerifier.Period.protocol NetworkVerifier.RunSpec.hosted id
      NetworkVerifier.RunSpec.case with takes := communicationTakes }

/-- Onsite's entries, in the subprotocols' order. Communication's, `space`, work's (`Core.Remote.V1.workOf`),
`bandwidth`, SPOT's (`Core.Remote.V1.sampledOf`) and `wiped` are their runs' own rounds; the policy's is its check on a
case made before the run. -/
def entries : List Composition.Entry :=
  [communication, Core.Remote.V1.policyOf tied ties, space, Core.Remote.V1.workOf tied ties, bandwidth,
    Core.Remote.V1.sampledOf tied ties, wiped]

/-- **Onsite as a spec** (`Composition.listOf`): the prover says the statement, which states the record, the window,
the store and what serving made once, the verifier sends it to every party, and then there is one run of each of
`entries` on it. -/
def list : Hosted := listOf "verity/onsite/v1" entries

/-- **Onsite's memory accounting as a spec**: one run each of `space`, `bandwidth` and `wiped`, on the statement the
prover says, which states the store once. -/
def memory : Hosted := listOf "verity/onsite/memory/v1" [space, bandwidth, wiped]

#guard memory.spec.parties == [.verifier, .prover, .attester "memory"]
#guard list.takes.map (·.1) == list.entries && list.takes.lookup bandwidth.hosted.spec.id == some bandwidthTakes

end Core.Onsite
