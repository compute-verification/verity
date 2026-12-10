/-
Remote Verity, what the verifier establishes with no hardware of its own at the site, is a list of specs:
`Core.Remote.V1.list` (`verity/remote/v1`), whose entries (`V1.entries`) are the inference-only policy (`policyOf`,
its check on a case made before the run), Pearl+'s run (`workOf`, `verity/pouw/pearl-plus/v1`: a served run's
retained passes, the work-weighted sample over their tiles at δ = 1/100, and the run's credit at Pearl's assumption)
and SPOT (`sampledOf`, `verity/sampled-proofs/v1`). The prover says the statement once, and then there is one run of
each entry on it. The policy and SPOT commit to one record (`V1.tied`).

Remote ties the run Pearl+ credits to the run's record (`V1.run`): Pearl+'s commitment names the digest of the
registration record its run is on, which must be the record the policy and SPOT commit to, so a run naming another
record rejects remote whatever the subprotocols answer. Pearl+'s check holds the passes to its execution phase record
W (the record `served_passes.py retain --executionPhase-record` writes, which registers each call's A rows and y and
each weight's B rows, ``pearl-b/<w>``, at the root of PoUW's tree of them), and remote ties W to the run's record
(`V1.executionPhase`): the policy's record must be chained right after W (its `previous` is W's digest), as the served
pipeline writes it, so the values the record takes from W are the ones Pearl+ credited. W states its version (its
header's ``version``). At version 2 the weights Pearl+'s tiles open B against are W's ``pearl-b/`` values, each
registered once in the run's record's log, and a version-2 W that registers no weight is refused, so PoUW's credited
work reads the weights that log registers. A W that states no version is version 1, written before W registered the
weights, and Pearl+'s verdict on it names its weights untied (`PouwVerifier.PearlPlus.WEIGHTS_UNTIED`): there the tie
is by the record alone, nothing holds PoUW's committed weights to the weights the record registers, and remote doesn't
establish that PoUW's credited work and the audited inference read the same weights. The audited circuit, cut at its
linears, reads no B row.

A stated exception: the policy's v0 publishes the declared division and each inference block's profile (its gates and
fresh-input bits) in the clear. Remote composes it for one run of record only, as an exception to
everything-zero-knowledge, and v1's private form (the division committed under hiding leaves, compliance proved, a
padded profile) replaces it.

The older composition of the same subprotocols, `tiedSameB` over their checks, is `CoreRemoteComposition`.
-/
module

public import CoreComposition.List
public import CoreComposition.Tie
public import InferenceOnlyVerifier.Protocol
public import PouwPearlPlus.Protocol
public import PouwPearlPlus.RunSpec
public import VStarRecursive.Sampled
public import VStarRecursive.SampledRun
meta import CoreComposition.List
meta import CoreComposition.Tie
meta import InferenceOnlyVerifier.Protocol
meta import PouwPearlPlus.Protocol
meta import PouwPearlPlus.RunSpec
meta import VStarRecursive.Sampled
meta import VStarRecursive.SampledRun

@[expose] public section

namespace Core.Remote

open Composition

/-- The record the policy's case commits to: its commitment's digest, as the policy decodes it. -/
def policyRecord (k : Case) : Option (List ByteArray) :=
  (InferenceOnlyVerifier.Protocol.protocol.commitment k.commitment).toOption.map fun c => [InferenceOnlyVerifier.Protocol.protocol.digest c]

namespace V1

/-- The subprotocols that must commit to one record: the policy and SPOT, as in v0. -/
def tied : List String := [InferenceOnlyVerifier.Protocol.protocolId, VStar.Recursive.Sampled.protocol.id]

/-- The record Pearl+'s case names: its commitment's `record`, as Pearl+ decodes it. -/
def runRecord (k : Case) : Option (List ByteArray) :=
  (PouwVerifier.PearlPlus.Protocol.commitmentOf k.commitment).toOption.map fun c => [c.record]

/-- Pearl+'s run on the policy's record. -/
def run : Tie :=
  ⟨"record", [(InferenceOnlyVerifier.Protocol.protocolId, policyRecord), (PouwVerifier.PearlPlus.Protocol.protocolId, runRecord)]⟩

/-- The execution phase record W Pearl+'s check holds the run's passes to: its digest, as Pearl+ decodes its commitment. -/
def runExecutionPhase (k : Case) : Option (List ByteArray) :=
  (PouwVerifier.PearlPlus.Protocol.commitmentOf k.commitment).toOption.map fun c => [c.windowDigest]

/-- The record the policy's record is chained right after (its `previous`), as the policy decodes its record; the empty
string of bytes, no record's digest, when it names none, so that a record chained after nothing is a stray. -/
def policyPrevious (k : Case) : Option (List ByteArray) :=
  (InferenceOnlyVerifier.Protocol.commitmentOf k.commitment).toOption.map fun c =>
    [((c.record.getObjValAs? String "previous").toOption.bind fun s => (Flock.unhex s).toOption).getD ByteArray.empty]

/-- Pearl+'s passes on the execution phase record the policy's record is chained right after: the values the run's record
takes from W are the ones Pearl+ credited. -/
def executionPhase : Tie :=
  ⟨"window", [(InferenceOnlyVerifier.Protocol.protocolId, policyPrevious), (PouwVerifier.PearlPlus.Protocol.protocolId, runExecutionPhase)]⟩

def ties : List Tie := [run, executionPhase]

/-- What the policy's parameters take from the list's statement, each key with its name there: the site log, the
program function's parameters, and the registered Program as the descriptor's text. -/
def policyTakes : List (String × String) :=
  [("log", "log"), ("parameters", "parameters"), ("program", "program_text")]

/-- What SPOT's parameters take from the list's statement, each key with its name there: the site log, the program
function's parameters and the registered Program, which the policy states too, and the rest of what serving
registered. -/
def sampledTakes : List (String × String) :=
  [("leaf_layer", "leaf_layer"), ("log", "log"), ("outputs", "registered_outputs"), ("parameters", "parameters"),
    ("partition", "partition"), ("ports", "ports"), ("program", "program"), ("query", "query"),
    ("registered", "registered"), ("row_schemas", "row_schemas"), ("window_root", "window_root"),
    ("work_table", "work_table")]

/-- The policy's entry in a list whose subprotocols `same` commit to one record and which `ties` tie: its check on a
case made before the run, its parameters taking `policyTakes` from the statement. -/
def policyOf (same : List String) (ties : List Tie) : Composition.Entry :=
  { Composition.Entry.ofCheck same ties InferenceOnlyVerifier.Protocol.protocol with takes := policyTakes }

/-- Work's entry in a list whose subprotocols `same` commit to one record and which `ties` tie: Pearl+'s run by its
own rounds, between the prover and the verifier, at the run after the epoch is served (`RunSpec.afterServing`), on
the salt session's commitment the verifier's device kept from the run before. That run opens the epoch, before the
list's: the passes fix the window record under its salt, and the list's statement states that record's digest. -/
def workOf (same : List String) (ties : List Tie) : Composition.Entry :=
  .ofRun same ties PouwVerifier.PearlPlus.Protocol.protocol.toProtocol PouwVerifier.PearlPlus.RunSpec.afterServingHosted
    id PouwVerifier.PearlPlus.RunSpec.case

/-- SPOT's entry in a list whose subprotocols `same` commit to one record and which `ties` tie: SPOT's run by its own
rounds (`VStar.Recursive.SampledRun`), whose last round is SPOT's check on the case the run's messages make, at the
coins the auditor's device answers after the registration record, its parameters taking `sampledTakes` from the
statement. -/
def sampledOf (same : List String) (ties : List Tie) : Composition.Entry :=
  { Composition.Entry.ofRun same ties VStar.Recursive.Sampled.protocol.toProtocol VStar.Recursive.SampledRun.hosted id
      VStar.Recursive.SampledRun.case with takes := sampledTakes }

/-- v1's entries, in the subprotocols' order. Work's and SPOT's are their runs' own rounds; the policy's is its check on
a case made before the run. -/
def entries : List Composition.Entry := [policyOf tied ties, workOf tied ties, sampledOf tied ties]

/-- **Remote as a spec** (`Composition.listOf`): the prover says the statement, which states the record, the window
and what serving made once, and then there is one run of each of `entries` on it. -/
def list : Hosted := Composition.listOf "verity/remote/v1" entries

#guard list.takes.lookup InferenceOnlyVerifier.Protocol.protocol.id == some policyTakes
#guard list.takes.map (·.1) == list.entries

end V1

end Core.Remote
