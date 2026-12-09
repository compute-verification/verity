/-
Remote Verity: what the verifier establishes with no hardware of its own at the site. Two composites, which differ in
their work subprotocol:

* `Core.Remote.V1.protocol` (`verity/remote/v1`), **the composite of record**: the inference-only policy, Pearl+'s run
  verdict (`PouwVerifier.PearlPlus.Protocol.protocol`, `verity/pouw/pearl-plus/v1`: a served run's retained passes, the
  work-weighted sample over their tiles at δ = 1/100, and the run's credit at Pearl's assumption) and SPOT.
  `Verity.Registration.Composite.remote` reads it.
* `Core.Remote.protocol` (`verity/remote/v0`), **development**: H1's period credit in Pearl+'s place, with the
  period's execution phases tied to the run's record (`executionPhases`). It is no verifier: `Core.Composites` doesn't list it, so no
  configuration names it, and no soundness theorem covers it; it runs only as its development executable (`remote`).

The id bumps with the work subprotocol, because an accepted answer of each means something different: v0's work is a
period's credit, every execution phase credited all or nothing and named on the run's record, and v1's is one run's credit at
Pearl's assumption at δ, published as Pearl+'s `Credit`; a caller that read a v0 answer as v1's would read an H1 period
credit as a Pearl+ run's. The cases each takes are different too (v1's work case is `verity/pouw/pearl-plus/v1`'s), so
neither accepts the other's input.

v1 ties the run Pearl+ credits to the run's record (`V1.run`): Pearl+'s commitment names the digest of the registration
record its run is on, which must be the record the policy and SPOT commit to, so a run naming another record
rejects v1 whatever the subprotocols answer. Pearl+'s check holds the passes to its execution phase record W (the record
`served_passes.py retain --executionPhase-record` writes, which registers each call's A rows and y and each weight's B rows,
``pearl-b/<w>``, at the root of PoUW's tree of them), and v1 ties W to the run's record (`V1.executionPhase`): the policy's
record must be chained right after W (its `previous` is W's digest), as the served pipeline writes it, so the values the
record takes from W are the ones Pearl+ credited. W states its version (its header's ``version``). At version 2 the
weights Pearl+'s tiles open B against are W's ``pearl-b/`` values, each registered once in the run's record's log, and
a version-2 W that registers no weight is refused, so PoUW's credited work reads the weights that log registers. A W
that states no version is version 1, written before W registered the weights, and Pearl+'s verdict on it names its
weights untied (`PouwVerifier.PearlPlus.WEIGHTS_UNTIED`): there the tie is by the record alone, nothing holds PoUW's
committed weights to the weights the record registers, and remote doesn't establish that PoUW's credited work and the
audited inference read the same weights. The audited circuit, cut at its linears, reads no B row.

v0's subprotocols are the inference-only policy (`InferenceOnlyCheck.Protocol.protocol`, `verity/inference-only/v0`: the registered
circuit divides into inference blocks within their gate and fresh-input budgets, which reads only the registered circuit
and the registered information and so needs no hardware at the site), work by proof of useful work over the period
(`PouwVerifier.Period.protocol`, `verity/pouw/period/v1`: the period's execution phases credited all or nothing), and
integrity by SPOT (`VStar.Recursive.Sampled.protocol`, `verity/sampled-proofs/v1`: one-stage v2's audit on the proofs
themselves, on the blobs the caller hands in; one-stage v1, whose verdicts are the evidence's, and the recursive audit,
which SPOT's soundness doesn't cover, are refused). `Core.Composition.tiedSameB` composes them on the caller's blobs:
every subprotocol accepts or remote doesn't, and any one's rejection rejects remote whatever the others answer. The policy's
commitment and SPOT's are the run's record, and both must commit to the same one; every execution phase of the period
must name that record as its Commit record (`executionPhases`). Two records reject remote whatever the subprotocols answer.
The tie is by the record alone: nothing here holds PoUW's committed weights to the weights the record registers, so
remote doesn't establish that PoUW's credited work and the audited inference read the same weights.

A stated exception: the policy's v0 publishes the declared division and each inference block's profile (its gates and
fresh-input bits) in the clear. Remote composes it for one run of record only, as an exception to
everything-zero-knowledge, and v1's private form (the division committed under hiding leaves, compliance proved, a
padded profile) replaces it.
-/
module

public import CoreComposition.Blobs
public import CoreComposition.Cases
public import CoreComposition.List
public import CoreComposition.Tie
public import InferenceOnlyVerifier.Protocol
public import PouwVerifier.Period
public import PouwPearlPlus.Protocol
public import PouwPearlPlus.RunSpec
public import Spot.OneStage
public import Spot.OneStageZk
public import VStarRecursive.Sampled
public import VStarRecursive.SampledRun
meta import CoreComposition.Blobs
meta import CoreComposition.Cases
meta import CoreComposition.List
meta import CoreComposition.Tie
meta import InferenceOnlyVerifier.Protocol
meta import PouwVerifier.Period
meta import PouwPearlPlus.Protocol
meta import PouwPearlPlus.RunSpec
meta import Spot.OneStage
meta import Spot.OneStageZk
meta import VStarRecursive.Sampled
meta import VStarRecursive.SampledRun

@[expose] public section

namespace Core.Remote

open Composition

/-- Remote's subprotocols, in the order of their ids. -/
def components : List BlobProtocol :=
  [InferenceOnlyVerifier.Protocol.protocol, PouwVerifier.Period.protocol, VStar.Recursive.Sampled.protocol]

/-- The subprotocols that must commit to one record: the policy and SPOT. -/
def tied : List String := [InferenceOnlyVerifier.Protocol.protocolId, VStar.Recursive.Sampled.protocol.id]

/-- The record the policy's case commits to: its commitment's digest, as the policy decodes it. -/
def policyRecord (k : Case) : Option (List ByteArray) :=
  (InferenceOnlyVerifier.Protocol.protocol.commitment k.commitment).toOption.map fun c => [InferenceOnlyVerifier.Protocol.protocol.digest c]

/-- The digests of the execution phase records a period's case names, in its close's order: each execution phase's Commit record as the
period's credit reads it (`PouwVerifier.Credit.commitOf?`, under the auditor's ledger); `none` when the evidence doesn't
decode or an execution phase names no Commit record, which the period refuses. -/
def executionPhaseRecords (k : Case) : Option (List ByteArray) := do
  let e ← (PouwVerifier.Period.evidenceOf k.evidence).toOption
  let .arr ws := e.windows | none
  ws.toList.mapM fun w => (PouwVerifier.Credit.commitOf? (PouwVerifier.get w "commit")).map (·.1)

/-- Every execution phase of the period on the policy's record. -/
def executionPhases : Tie :=
  ⟨"record", [(InferenceOnlyVerifier.Protocol.protocolId, policyRecord), (PouwVerifier.Period.protocolId, executionPhaseRecords)]⟩

def protocol : BlobProtocol := tiedSameB "verity/remote/v0" tied [executionPhases] components

/-- A case of the subprotocol `id` that its own `answer` refuses: empty parameters, commitment and evidence. -/
private def refusedAs (id : String) : Case :=
  { id := id, params := "{}", commitment := ByteArray.empty, evidence := ByteArray.empty }

private def refused (P : BlobProtocol) : Case := refusedAs P.id

private def answer (xs : List Case) : Answer := Cases.answerCases (protocol.on #[]) xs ⟨(List.replicate 64 0).toArray⟩

private def contains (s pat : String) : Bool := (s.splitOn pat).length > 1

#guard orderedB components
#guard components.map (·.id) ==
  ["verity/inference-only/v0", "verity/pouw/period/v1", "verity/sampled-proofs/v1"]
#guard tied.all fun s => (components.map (·.id)).contains s
#guard executionPhases.names.all fun n => (components.map (·.id)).contains n.1

-- every subprotocol refuses its case: remote rejects on each, and makes nothing public
private def allRefused : Answer := answer (components.map refused)
#guard allRefused.verdict == .reject
#guard allRefused.published.isNone && allRefused.profile.isNone
#guard allRefused.reason.map (·.startsWith "verity/inference-only/v0 reject: params: ") == some true
#guard allRefused.reason.map (contains · "; verity/pouw/period/v1 reject: params: ") == some true
#guard allRefused.reason.map (contains · "; verity/sampled-proofs/v1 reject: params: ") == some true
#guard (answer [refused PouwVerifier.Period.protocol, refused VStar.Recursive.Sampled.protocol]).reason ==
  some "params: verity/inference-only/v0 is missing"
#guard (answer [refused InferenceOnlyVerifier.Protocol.protocol, refused PouwVerifier.Period.protocol]).reason ==
  some "params: verity/sampled-proofs/v1 is missing"
-- PoUW's execution phase check is not remote's work subprotocol, and neither v1's nor v2's one-stage audit alone is its
-- integrity subprotocol
#guard (answer [refused InferenceOnlyVerifier.Protocol.protocol, refusedAs "verity/pouw/v1",
    refused VStar.Recursive.Sampled.protocol]).reason ==
  some "params: verity/pouw/v1 is not a component of this composition"
#guard (answer [refused InferenceOnlyVerifier.Protocol.protocol, refused PouwVerifier.Period.protocol,
    refused Spot.OneStage.protocol]).reason ==
  some "params: verity/sampled-proofs/one-stage/v1 is not a component of this composition"
#guard (answer [refused InferenceOnlyVerifier.Protocol.protocol, refused PouwVerifier.Period.protocol,
    refused Spot.OneStageZk.protocol]).reason ==
  some "params: verity/sampled-proofs/one-stage/v2 is not a component of this composition"

/-- A registration record every record reader decodes, an execution phase's Commit record among them. -/
private def record (n : Nat) : String := s!"\{\"format\":\"verity/registration/v2\",\"n\":{n},\"registered\":[]}"

private def committing (P : BlobProtocol) (r : String) : Case := { refused P with commitment := r.toUTF8 }

private def recordsOf (policy period sampled : String) : Answer :=
  answer [committing InferenceOnlyVerifier.Protocol.protocol policy, committing PouwVerifier.Period.protocol period,
    committing VStar.Recursive.Sampled.protocol sampled]

-- the policy and SPOT on one record: the tie holds, and the verdict is the subprotocols' (each refuses its
-- params)
#guard (recordsOf (record 0) "[]" (record 0)).reason.map
  (·.startsWith "verity/inference-only/v0 reject: params: ") == some true
-- the policy's record is not SPOT's: remote rejects on the tie, whatever the subprotocols answer
#guard (recordsOf (record 1) "[]" (record 0)).verdict == .reject
#guard (recordsOf (record 1) "[]" (record 0)).published.isNone
#guard (recordsOf (record 1) "[]" (record 0)).reason.map
  (·.startsWith "record: verity/inference-only/v0 committed ") == some true
#guard (recordsOf (record 1) "[]" (record 0)).reason.map
  (contains · ", verity/sampled-proofs/v1 committed ") == some true
#guard !((recordsOf (record 1) "[]" (record 0)).reason.map (contains · "reject: params")).getD true

-- a period's execution phases name records by their Commit records' digests, which are the policy's and SPOT's digests
-- of one record; an execution phase on another record is a stray
private def executionPhaseOn (r : String) : String := s!"\{\"commit\":\"{Flock.hexOf r.toUTF8}\"}"
private def monitoringPeriodOn (rs : List String) : Case :=
  { refused PouwVerifier.Period.protocol with
    evidence := ("{\"pins\":[],\"windows\":[" ++ ",".intercalate (rs.map executionPhaseOn) ++ "]}").toUTF8 }
private def strayOf (policy : String) (rs : List String) : Option String :=
  executionPhases.strays [committing InferenceOnlyVerifier.Protocol.protocol policy, monitoringPeriodOn rs]
#guard (executionPhaseRecords (monitoringPeriodOn [record 0, record 0])).map (·.length) == some 2
#guard executionPhaseRecords (monitoringPeriodOn [record 0]) == policyRecord (committing InferenceOnlyVerifier.Protocol.protocol (record 0))
#guard policyRecord (committing InferenceOnlyVerifier.Protocol.protocol (record 0)) ==
  (VStar.Recursive.Sampled.protocol.commitment (record 0).toUTF8).toOption.map
    fun c => [VStar.Recursive.Sampled.protocol.digest c]
#guard strayOf (record 0) [record 0, record 0] == none
-- an execution phase on another record
#guard strayOf (record 0) [record 0, record 1] ==
  some "record: verity/inference-only/v0 and verity/pouw/period/v1 named different values"
-- every execution phase on a record that isn't the policy's
#guard (strayOf (record 1) [record 0]).isSome
-- an execution phase naming no Commit record leaves the period to refuse it
#guard strayOf (record 0) [record 0, "{}"] == none

/-! ### One execution phase's registration in the log, and the run's record reusing it

`W` is the serving process's registration of an execution phase's tables, the log's first record, in the form a served execution phase
writes it. `R`, the run's registration record, is chained after it (`previous`) and registers those tables under the
names PoUW's Commit gives them (`PouwVerifier.Credit.commitRows`, `commitIds`) as output values that reuse `W`'s entries
(`outputs`). The policy's case, SPOT's (one-stage v2's, `Spot.OneStageZk`) and the period's one execution phase
all name `R`. `R` registers one execution phase's tables, so a period credits at most one execution phase on it: every execution phase must name
`R` (`executionPhases`), and PoUW's ROOTS1 holds each execution phase's tables to `R`'s (`Internal.arow`). -/

open Lean (Json)

private def rep (b : String) : String := String.join (List.replicate 64 b)
private def jsonOf (s : String) : Json := (Json.parse s).toOption.getD .null
private def textOf (j : Json) : String := (Flock.canon j).toOption.getD ""
private def digestOf (j : Json) : String := (Spot.Docket.digestHex j).toOption.getD ""

/-- A table of `leaves` rows of one 16-bit word. -/
private def tableEntry (value root domain : String) (leaves : Nat) : Json :=
  Json.mkObj [("domain", domain), ("leaves", leaves), ("root", root), ("value", value), ("words", 1)]

/-- The execution phase's round-0 A table at K = 64, one call of M = 4 rows of one chunk, and its round-0 input-ids table. -/
private def executionPhaseA : Json := tableEntry "pouw/h1/a/64@0" (rep "ab") (rep "a1") 4
private def executionPhaseIds : Json := tableEntry "pouw/h1/ids@0" (rep "ba") (rep "a2") 8

private def recW : Json := Json.mkObj [("format", "verity/registration/v2"), ("previous", Json.null),
  ("program", rep "11"), ("protocol", Spot.Docket.PROTOCOL),
  ("registered", Json.arr #[executionPhaseA, executionPhaseIds]),
  ("window", Json.mkObj [("entry", 0), ("kind", "served"), ("open_root", rep "0e"), ("refused", Json.arr #[])])]

/-- The audited circuit: one `CoreSpotPair` instance over `x`, beside the execution phase's two tables as registered
parameters. -/
private def descriptor : String :=
  r#"{"annotations":{},"boolean":{"CoreSpotXor8_v1":"StandIn[CoreSpotXor8]_v1"},"callees":["CoreSpotXor8_v1","Input8_v1","RegisteredInput16_v1","CoreSpotPair_v0","Const1[0x0]_v1"],"definitions":{"Const1[0x0]_v1":{"form":"primitive","id":"Const1[0x0]_v1","params":[],"ret":["Value",1]},"CoreSpotPair_v0":{"bindings":{},"body":{"nodes":[{"args":[{"refs":{"affine":["p",0,0,1]},"type":0},{"refs":{"affine":["p",0,1,1]},"type":0}],"fn":0,"form":"primitive","out":0}],"params":[["x",["Array",2,["Value",8]]]],"ret":{"affine":["n",0,0,1]},"ret_type":["Value",8]},"form":"composite","id":"CoreSpotPair_v0"},"CoreSpotXor8_v1":{"form":"primitive","id":"CoreSpotXor8_v1","params":[["a",["Value",8]],["b",["Value",8]]],"ret":["Value",8]},"Input8_v1":{"form":"primitive","id":"Input8_v1","params":[],"ret":["Value",8]},"RegisteredInput16_v1":{"form":"primitive","id":"RegisteredInput16_v1","params":[],"ret":["Value",16]},"Root[CoreRemoteReuse_v0{N=1}]_v1":{"bindings":{},"body":{"nodes":[{"args":[],"axes":[],"fn":1,"form":"batch","n":2,"out":1},{"args":[],"axes":[],"fn":2,"form":"batch","n":8,"out":2},{"args":[],"axes":[],"fn":2,"form":"batch","n":4,"out":3},{"args":[{"refs":{"affine":["n",0,0,2]},"type":4}],"axes":[0],"fn":3,"form":"batch","n":1,"out":5}],"params":[],"ret":{"affine":["n",3,0,1]},"ret_type":["Array",1,["Value",8]]},"form":"composite","id":"Root[CoreRemoteReuse_v0{N=1}]_v1"},"StandIn[CoreSpotXor8]_v1":{"bindings":{},"body":{"nodes":[{"args":[],"fn":4,"form":"primitive","out":6}],"params":[["a",["Array",8,["Value",1]]],["b",["Array",8,["Value",1]]]],"ret":{"explicit":[["n",0,0],["n",0,0],["n",0,0],["n",0,0],["n",0,0],["n",0,0],["n",0,0],["n",0,0]]},"ret_type":["Array",8,["Value",1]]},"form":"composite","id":"StandIn[CoreSpotXor8]_v1"}},"program_fn":"CoreRemoteReuse_v0{N=1}","root":"Root[CoreRemoteReuse_v0{N=1}]_v1","schema":"verity-ir/descriptor/v2","types":[["Value",8],["Array",2,["Value",8]],["Array",8,["Value",16]],["Array",4,["Value",16]],["Array",1,["Array",2,["Value",8]]],["Array",1,["Value",8]],["Value",1]]}"#

private def signature : Json := jsonOf
  r#"[["x",["Array",1,["Array",2,["Value",8]]]],["input-ids/0",["Array",8,["Value",16]]],["row-table/0/k64",["Array",4,["Value",16]]]]"#

private def circuit : String :=
  match Flock.Program.decode descriptor.toUTF8 with
  | .ok P => Flock.hexOf P.sha512
  | .error _ => ""

private def query : Json := jsonOf r#"{"name":"Q_template_instance","params":{"template":"CoreSpotPair_v0"},"version":0}"#
private def partition : Json := Json.mkObj [("program", circuit), ("query", query)]
private def samplingDesign : Json := jsonOf r#"{"k":1,"law":"subset"}"#
private def ports : Json := Json.mkObj [("out", Json.mkObj [("domain", rep "d1"), ("leaves", 2)]),
  ("x", Json.mkObj [("domain", rep "d2"), ("leaves", 1)])]

/-- The run's record after `previous`, registering `registered`. -/
private def runRecord (previous : Json) (registered : Array Json) : Json := Json.mkObj [("anchors", Json.arr #[]),
  ("format", "verity/registration/v2"), ("law", samplingDesign), ("leaf_layer", rep "ee"),
  ("partition", (Spot.Partition.digest partition).getD ""), ("population", 1), ("previous", previous),
  ("program", circuit), ("protocol", Spot.Docket.PROTOCOL),
  ("query", (Spot.Docket.queryDigest query).toOption.getD ""), ("registered", Json.arr registered),
  ("roots", Json.arr #[Json.mkObj [("domain", rep "d1"), ("leaves", 2), ("port", "out"), ("root", rep "cd")],
    Json.mkObj [("domain", rep "d2"), ("leaves", 1), ("port", "x"), ("root", rep "ab")]]),
  ("scheme", "frame-v3-sha512/hm96-sha512"), ("window", Json.mkObj [("kind", "served"), ("run", "r-1")])]

/-- `W`'s tables under the Commit's names: its entries, root and domain included. -/
private def reused : Array Json := #[executionPhaseA.setObjVal! "value" (PouwVerifier.Credit.commitRows 0 64),
  executionPhaseIds.setObjVal! "value" (PouwVerifier.Credit.commitIds 0)]

private def recR : Json := runRecord (digestOf recW) reused

/-- Each of the Commit's names an output value reusing `record`'s entry of the execution phase's table. -/
private def outputsOf (record : String) : Json := Json.mkObj [
  (PouwVerifier.Credit.commitIds 0, Json.mkObj [("record", record), ("value", "pouw/h1/ids@0")]),
  (PouwVerifier.Credit.commitRows 0 64, Json.mkObj [("record", record), ("value", "pouw/h1/a/64@0")])]

/-- The verifier's own registered file (`verity-verify-proof --registered`'s): `R`'s tables under the Commit's names, which no
proof block of the audited circuit reads. -/
private def readsFile : Json := Json.mkObj [("format", Flock.Registered.FORMAT), ("ports", Json.mkObj (reused.toList.map
  fun x => ((x.getObjValD "value").getStr?.toOption.getD "", Json.mkObj [("domain", x.getObjValD "domain"),
    ("leaves", x.getObjValD "leaves"), ("reads", Json.arr #[Json.null]), ("root", x.getObjValD "root"),
    ("value", x.getObjValD "value"), ("words", x.getObjValD "words")])))]

/-- The auditor's challenger, whose signed release the sample's coins come in: an LMS key over SHA-512 at `Lms.deployed`'s
parameters, the only ones v2 reads a challenger's signatures under (`OneStageZk.KEY_PARAMS`). -/
private def challenger : Json := Json.mkObj [("key", Json.mkObj [("H", 20), ("W", 1),
  ("public", String.join (List.replicate 80 "c1"))]), ("label", "draw")]

/-- One-stage v2's params: v1's over the log `log`, with `outputs`, the challenger and `W`'s open root as the execution phase's,
and `proofs`, the public file's SHA-512 and the verifier's registered file (the circuit file is derived from C and the partition). -/
private def sampledParams (log : Array Json) (outputs : Option Json) : Json := Json.mkObj ([("anchors", Json.arr #[]),
  ("challenger", challenger), ("delta", "1/10"), ("law", samplingDesign), ("leaf_layer", rep "ee"),
  ("log", Json.arr log), ("parameters", signature), ("partition", partition), ("ports", ports),
  ("program", jsonOf descriptor),
  ("proofs", Json.mkObj [("public", rep "c2"), ("registered", readsFile)]),
  ("query", query), ("registered", Json.mkObj [(PouwVerifier.Credit.commitIds 0, 1), (PouwVerifier.Credit.commitRows 0 64, 1)]),
  ("scheme", "frame-v3-sha512/hm96-sha512"), ("window_root", rep "0e"), ("work_table", Json.null)] ++
    (outputs.map fun o => [("outputs", o)]).getD [])

/-- One-stage v2's evidence of an audit that drew the one unit and proved it in one session: the session's record's
SHA-512 (`proofs`) in place of verdicts, and coins no challenger signed. -/
private def sampledEvidence (rec : Json) : Json :=
  Json.mkObj [("coins", Json.mkObj []), ("draw", jsonOf r#"{"k":1,"law":"subset","population":1,"units":[0]}"#),
    ("instances", 1),
    ("proofs", Json.mkObj [("sessions", Json.arr #[Json.mkObj [("name", rep "ab"), ("record", rep "c3"),
      ("reps", Json.mkObj [])]])]),
    ("proved_units", jsonOf "[0]"), ("receipt", Json.mkObj [("registration", digestOf rec)]),
    ("served", Json.null), ("session_roots", Json.null), ("sessions", Json.arr #[rep "ab"]),
    ("statement", jsonOf r#"{"instances":1}"#)]

/-- The policy's case on `rec` after `log`, declaring the audited circuit as one inference block of its 15 gates. -/
private def policyOn (log : Array Json) (rec : Json) : Case :=
  { id := InferenceOnlyVerifier.Protocol.protocolId,
    params := textOf (Json.mkObj [("alpha", jsonOf "[961,1]"), ("gamma", 15), ("log", Json.arr log),
      ("parameters", signature), ("program", descriptor)]),
    commitment := (textOf rec).toUTF8,
    evidence := r#"{"owner":["input","input","input",0],"provenance":[],"theta":[]}"#.toUTF8 }

private def sampledOn (log : Array Json) (outputs : Option Json) (rec : Json) : Case :=
  { id := VStar.Recursive.Sampled.protocol.id, params := textOf (sampledParams log outputs),
    commitment := (textOf rec).toUTF8, evidence := (textOf (sampledEvidence rec)).toUTF8 }

/-- The period's parameters: period `p`, naming no session. -/
private def periodParams : String := r#"{"key":null,"main":[],"name":"p","sessions":[]}"#

/-- A period of one execution phase per record of `recs`, each naming it as its Commit record, under an empty ledger. -/
private def monitoringPeriodNaming (recs : List Json) : Case :=
  { id := PouwVerifier.Period.protocolId, params := periodParams, commitment := "[]".toUTF8,
    evidence := (textOf (Json.mkObj [("pins", Json.arr #[]), ("windows", Json.arr (recs.map fun r =>
      Json.mkObj [("commit", Flock.hexOf (textOf r).toUTF8)]).toArray)])).toUTF8 }

private def answerOf (P : Core.Protocol) (k : Case) : Answer := P.answer k.params.toUTF8 k.commitment k.evidence

private def noBlobs (P : BlobProtocol) : Core.Protocol := P.onBlobs (Core.Blobs.ofArray #[])

/-- The binding of the components' digests on the cases `xs`, as `cs` decode their commitments. -/
private def boundOn (cs : List Core.Protocol) (xs : List Case) : ByteArray :=
  (binding "verity/remote/v0" (answersOf cs (xs.map fun x => ⟨x.id, x.params⟩) xs)).getD ByteArray.empty

-- every reader of remote reads one record, `R`: the policy's, SPOT's and the execution phase's Commit record
#guard (policyRecord (policyOn #[recW] recR)).map (·.map Flock.hexOf) == some [digestOf recR]
#guard committedBy VStar.Recursive.Sampled.protocol.id (components.map noBlobs)
  [policyOn #[recW] recR, monitoringPeriodNaming [recR], sampledOn #[recW] (some (outputsOf (digestOf recW))) recR] ==
    (policyRecord (policyOn #[recW] recR)).bind List.head?
#guard executionPhaseRecords (monitoringPeriodNaming [recR]) == policyRecord (policyOn #[recW] recR)
#guard (PouwVerifier.Credit.commitOf? (.str (Flock.hexOf (textOf recR).toUTF8))).map (Flock.hexOf ·.1) ==
  some (digestOf recR)

private def policy (log : Array Json) : Answer := answerOf InferenceOnlyVerifier.Protocol.protocol (policyOn log recR)
private def sampled (log : Array Json) (outputs : Option Json) : Answer :=
  answerOf (noBlobs VStar.Recursive.Sampled.protocol) (sampledOn log outputs recR)

/-- The verdicts `verity-verify-proof verify --zk` writes for `e`'s sessions (`OneStageZk.verdictJson`'s names), each of record
and accepting, reporting the roots it opened `rec`'s registered values against. -/
private def grantedOf (rec : Json) (e : Spot.OneStageZk.Evidence) : Array (String × Json) :=
  let reads := match rec.getObjValD "registered" with
    | .arr xs => xs.toList.flatMap fun x => [0, 1].map fun (i : Nat) =>
      (s!"{(x.getObjValD "value").getStr?.toOption.getD ""}.{i}",
        Json.mkObj [("root", x.getObjValD "root"), ("value", x.getObjValD "value")])
    | _ => []
  e.sessions.map fun s => (s!"flock-verify/{s.name}", Json.mkObj [("accepted", true), ("of_record", true),
    ("registered", Json.mkObj reads), ("session", s.name)])

/-- SPOT with its sample's coins and its sessions' proofs granted: `VStar.Recursive.Sampled.protocol`'s decoders
and digest, and at one level the check `OneStageZk.checkBlobsAt` ends in, v1's `check` on the verdicts the
sessions' run gives (`grantedOf`), held to the caller's check as SPOT holds it (`VStar.Recursive.Caller.gate`);
two levels refused. -/
private def proved : Core.Protocol where
  id := VStar.Recursive.Sampled.PROTOCOL
  Params := VStar.Recursive.Sampled.Params
  Commitment := Spot.OneStage.Commitment
  Evidence := VStar.Recursive.Sampled.Evidence
  Public := Spot.OneStage.Public
  Profile := Core.Integrity
  params := VStar.Recursive.Sampled.paramsOfJson
  commitment := Spot.OneStage.commitmentOf
  evidence := VStar.Recursive.Sampled.evidenceOf
  digest c := c.digest
  check p c e := match p, e with
    | .inl p, .inl e => VStar.Recursive.Caller.gate c.record p.base.verifier
      (Spot.OneStage.check p.base c { e.base with verdicts := grantedOf c.record e })
    | _, _ => .reject "one level only"
  publicJson := Spot.OneStage.publicJson
  profileJson := Core.Integrity.toJson

private def provedOn (log : Array Json) (outputs : Option Json) : Answer := answerOf proved (sampledOn log outputs recR)

-- the policy accepts `R` after `W`, the log's first record, whose digest `R`'s previous names; with no `W` before it, the
-- log's chain refuses `R` (`trusted`)
#guard (policy #[recW]).verdict == .accept
#guard (policy #[]).verdict == .reject
#guard (policy #[]).reason.map (·.startsWith "trusted: ") == some true

-- SPOT's one-stage form is v2's: with no blob and coins no challenger signed, it refuses `R` before any session is
-- verified; v1's form of the audit, its verdicts the evidence's, is refused by name
#guard (sampled #[recW] (some (outputsOf (digestOf recW)))).verdict == .reject
#guard (sampled #[recW] (some (outputsOf (digestOf recW)))).reason.map (·.startsWith "coins: ") == some true
#guard (answerOf (noBlobs VStar.Recursive.Sampled.protocol) { sampledOn #[recW] (some (outputsOf (digestOf recW))) recR with
    evidence := (textOf (Json.mkObj [("verdicts", Json.mkObj [])])).toUTF8 }).reason ==
  some s!"evidence: the evidence names no proofs: {VStar.Recursive.Sampled.V1_REFUSED}"

-- with the coins and the session's proofs granted, v2 accepts `R` after `W`, its tables output values that reuse `W`'s
-- entries; it refuses `R` without the outputs (`R7-domain`: R7 holds the tables to the audited circuit's own domains,
-- which `W`'s are not), with outputs naming a record that isn't the log's (`R7-output`), and with no `W` in the log
-- (`R6-previous` too)
#guard (provedOn #[recW] (some (outputsOf (digestOf recW)))).verdict == .accept
#guard (provedOn #[recW] none).verdict == .reject
#guard (provedOn #[recW] none).reason == some "registration: R7-domain"
#guard (provedOn #[recW] (some (outputsOf (rep "77")))).verdict == .reject
#guard (provedOn #[recW] (some (outputsOf (rep "77")))).reason == some "registration: R7-output, R7-domain"
#guard (provedOn #[] (some (outputsOf (digestOf recW)))).verdict == .reject
#guard (provedOn #[] (some (outputsOf (digestOf recW)))).reason == some "registration: R6-previous, R7-output, R7-domain"

-- PoUW's ROOTS1 (`Internal.arow`) holds the execution phase's tables to `R`'s, which are `W`'s entries; `W` registers them under
-- the execution phase's names, not the Commit's
private def rounds : Array Json := #[Json.mkObj [("request_table", rep "cd"), ("requests", Flock.hexOf
  (PouwVerifier.Credit.requestsRoot ((Flock.unhex (rep "cd")).toOption.getD .empty) ((Flock.unhex (rep "ba")).toOption.getD .empty)))]]
private def layout : Json := jsonOf r#"{"calls":[["q",0]],"linears":[["q",64,64]],"m":4,"tile":[4,64]}"#
private def arowOn (rec : Json) : Option (Except (String × String) Unit) :=
  (PouwVerifier.Credit.commitOf? (.str (Flock.hexOf (textOf rec).toUTF8))).map fun (_, reg) =>
    PouwVerifier.Credit.Internal.arow rounds (Json.arr #[executionPhaseA, executionPhaseIds]) reg layout "pouw/h1/"
#guard (arowOn recR).map (·.toOption.isSome) == some true
#guard (arowOn recW).map (fun r => match r with | .error (c, _) => c | .ok _ => "ok") == some "arow"

-- the tie: the period's one execution phase on `R` holds it, an execution phase on `W` is a stray
#guard executionPhases.strays [policyOn #[recW] recR, monitoringPeriodNaming [recR]] == none
#guard executionPhases.strays [policyOn #[recW] recR, monitoringPeriodNaming [recW]] ==
  some s!"record: {InferenceOnlyVerifier.Protocol.protocolId} and {PouwVerifier.Period.protocolId} named different values"

-- remote on the three cases: the policy accepts `R` and the execution phase names it, so remote's refusals are the period's own,
-- whose credit reads an auditor's ledger, here empty, and SPOT's, whose coins no challenger signed
private def remoteOn (executionPhase : Json) : Answer :=
  let xs := [policyOn #[recW] recR, monitoringPeriodNaming [executionPhase], sampledOn #[recW] (some (outputsOf (digestOf recW))) recR]
  Cases.answerCases (protocol.on #[]) xs (boundOn (components.map noBlobs) xs)
#guard (remoteOn recR).verdict == .reject
#guard (remoteOn recR).reason.map (·.startsWith s!"{PouwVerifier.Period.protocolId} reject: period: ") == some true
#guard (remoteOn recR).reason.map (contains · s!"; {VStar.Recursive.Sampled.protocol.id} reject: coins: ") == some true
#guard (remoteOn recR).reason.map (contains · s!"{InferenceOnlyVerifier.Protocol.protocolId} reject") == some false

/-- The period with its credit granted: `PouwVerifier.Period.protocol`'s decoders and digest, its check crediting one execution phase
whatever the ledger and the execution phase say. -/
private def credited : Core.Protocol where
  id := PouwVerifier.Period.protocolId
  Params := PouwVerifier.Period.Params
  Commitment := PouwVerifier.Period.Commitment
  Evidence := PouwVerifier.Period.Evidence
  Public := PouwVerifier.Period.Published
  Profile := PouwVerifier.Period.Profile
  params := PouwVerifier.Period.paramsOf
  commitment := PouwVerifier.Period.commitmentOf
  evidence := PouwVerifier.Period.evidenceOf
  digest := PouwVerifier.Period.Commitment.digest
  check p _ _ := .accept ⟨⟨[[0]], [0], 1, PouwVerifier.Credit.DELTA, [none]⟩, p.key, [], 0, 1⟩ ⟨p.name, 1⟩
  publicJson := PouwVerifier.Period.Published.toJson
  profileJson := PouwVerifier.Period.profileJson

/-- Remote's composition (`tiedSame` over its records and its tie) with the period's credit and SPOT's coins and
proofs granted. -/
private def crediting : Core.Protocol :=
  tiedSame "verity/remote/v0" tied [executionPhases] [InferenceOnlyVerifier.Protocol.protocol, credited, proved]

private def creditingOn (executionPhase : Json) : Answer :=
  let xs := [policyOn #[recW] recR, monitoringPeriodNaming [executionPhase], sampledOn #[recW] (some (outputsOf (digestOf recW))) recR]
  let cs := [InferenceOnlyVerifier.Protocol.protocol, credited, proved]
  Cases.answerCases crediting xs (boundOn cs xs)

-- with those granted, remote accepts the one execution phase on `R`, and refuses an execution phase on `W` by its tie
#guard (creditingOn recR).verdict == .accept
#guard (creditingOn recW).verdict == .reject
#guard (creditingOn recW).reason ==
  some s!"record: {InferenceOnlyVerifier.Protocol.protocolId} and {PouwVerifier.Period.protocolId} named different values"

/-! ## `verity/remote/v1`, the composite of record -/

namespace V1

/-- v1's subprotocols, in the order of their ids: Pearl+'s run verdict is the work component. -/
def components : List BlobProtocol :=
  [InferenceOnlyVerifier.Protocol.protocol, PouwVerifier.PearlPlus.Protocol.protocol, VStar.Recursive.Sampled.protocol]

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

def protocol : BlobProtocol := tiedSameB "verity/remote/v1" tied ties components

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

#guard list.spec.id == protocol.id && list.spec.parties == [.verifier, .prover]
#guard entries.map (·.hosted.spec.id) == components.map (·.id)
#guard list.entries == components.map (·.id)
#guard list.takes.lookup InferenceOnlyVerifier.Protocol.protocol.id == some policyTakes
#guard list.takes.map (·.1) == list.entries
-- the values each subprotocol's statement names: the policy's the record (its commitment and Pearl+'s run) and the
-- window, Pearl+'s both, SPOT's the record
#guard components.map (fun P => (readers tied ties P.toProtocol).map (·.1)) ==
  [["record", "record", "window"], ["record", "window"], ["record"]]

private def answerV1 (xs : List Case) : Answer := Cases.answerCases (protocol.on #[]) xs ⟨(List.replicate 64 0).toArray⟩

#guard orderedB components
#guard components.map (·.id) ==
  ["verity/inference-only/v0", "verity/pouw/pearl-plus/v1", "verity/sampled-proofs/v1"]
#guard tied.all fun s => (components.map (·.id)).contains s

-- every subprotocol refuses its case: v1 rejects on each, and makes nothing public
private def allRefused : Answer := answerV1 (components.map refused)
#guard allRefused.protocol == "verity/remote/v1"
#guard allRefused.verdict == .reject
#guard allRefused.published.isNone && allRefused.profile.isNone
#guard allRefused.reason.map (·.startsWith "verity/inference-only/v0 reject: params: ") == some true
#guard allRefused.reason.map (contains · "; verity/pouw/pearl-plus/v1 reject: params: ") == some true
#guard allRefused.reason.map (contains · "; verity/sampled-proofs/v1 reject: params: ") == some true
#guard (answerV1 [refused InferenceOnlyVerifier.Protocol.protocol, refused VStar.Recursive.Sampled.protocol]).reason ==
  some "params: verity/pouw/pearl-plus/v1 is missing"
-- H1's period is not v1's work subprotocol: a v0 case set is refused
#guard (answerV1 [refused InferenceOnlyVerifier.Protocol.protocol, refused PouwVerifier.Period.protocol,
    refused VStar.Recursive.Sampled.protocol]).reason ==
  some "params: verity/pouw/period/v1 is not a component of this composition"
-- and Pearl+ is not v0's
#guard (answer [refused InferenceOnlyVerifier.Protocol.protocol, refused PouwVerifier.PearlPlus.Protocol.protocol,
    refused VStar.Recursive.Sampled.protocol]).reason ==
  some "params: verity/pouw/pearl-plus/v1 is not a component of this composition"

-- the policy's record is not SPOT's: v1 rejects on the tie, whatever the subprotocols answer
private def recordsOfV1 (policy sampled : String) : Answer :=
  answerV1 [committing InferenceOnlyVerifier.Protocol.protocol policy, refused PouwVerifier.PearlPlus.Protocol.protocol,
    committing VStar.Recursive.Sampled.protocol sampled]
#guard (recordsOfV1 (record 0) (record 0)).reason.map
  (·.startsWith "verity/inference-only/v0 reject: params: ") == some true
#guard (recordsOfV1 (record 1) (record 0)).verdict == .reject
#guard (recordsOfV1 (record 1) (record 0)).reason.map
  (·.startsWith "record: verity/inference-only/v0 committed ") == some true

-- Pearl+'s run names a record by its digest, the policy's and SPOT's digest of it; a run naming another
-- record is a stray
#guard run.names.all fun n => (components.map (·.id)).contains n.1
private def digestOf (r : String) : ByteArray :=
  ((policyRecord (committing InferenceOnlyVerifier.Protocol.protocol r)).bind (·.head?)).getD ByteArray.empty
private def pearlIn (r w : String) : Case :=
  { refused PouwVerifier.PearlPlus.Protocol.protocol with
    commitment := ("{\"manifests\":[{}],\"record\":\"" ++ Flock.hexOf (digestOf r) ++
      "\",\"window\":{\"dropped\":[],\"record\":" ++ w ++ ",\"rounds\":null}}").toUTF8 }
private def pearlOn (r : String) : Case := pearlIn r (record 9)
private def runStray (policy run : String) : Option String :=
  V1.run.strays [committing InferenceOnlyVerifier.Protocol.protocol policy, pearlOn run]
#guard (digestOf (record 0)).size == 64
#guard runRecord (pearlOn (record 0)) == policyRecord (committing InferenceOnlyVerifier.Protocol.protocol (record 0))
#guard runStray (record 0) (record 0) == none
#guard runStray (record 1) (record 0) ==
  some "record: verity/inference-only/v0 and verity/pouw/pearl-plus/v1 named different values"
-- a run whose commitment doesn't decode leaves Pearl+ to refuse it
#guard V1.run.strays [committing InferenceOnlyVerifier.Protocol.protocol (record 0), refused PouwVerifier.PearlPlus.Protocol.protocol] ==
  none

-- Pearl+'s passes are tied to its execution phase record W, and the policy's record must be chained right after W: one chained
-- after another record, or after none, is a stray
private def chainedAfter (n : Nat) (w : String) : String :=
  s!"\{\"format\":\"verity/registration/v2\",\"n\":{n},\"previous\":\"{Flock.hexOf (digestOf w)}\",\"registered\":[]}"
private def executionPhaseStray (policy : String) (w : String) : Option String :=
  V1.executionPhase.strays [committing InferenceOnlyVerifier.Protocol.protocol policy, pearlIn policy w]
#guard executionPhase.names.all fun n => (components.map (·.id)).contains n.1
#guard runExecutionPhase (pearlIn (record 0) (record 9)) == some [digestOf (record 9)]
#guard policyPrevious (committing InferenceOnlyVerifier.Protocol.protocol (chainedAfter 0 (record 9))) == some [digestOf (record 9)]
#guard executionPhaseStray (chainedAfter 0 (record 9)) (record 9) == none
#guard executionPhaseStray (chainedAfter 0 (record 8)) (record 9) ==
  some "window: verity/inference-only/v0 and verity/pouw/pearl-plus/v1 named different values"
#guard (executionPhaseStray (record 0) (record 9)).isSome
-- both ties hold on a run on the policy's record whose W that record is chained right after
#guard (ties.findSome? (·.strays [committing InferenceOnlyVerifier.Protocol.protocol (chainedAfter 0 (record 9)),
  pearlIn (chainedAfter 0 (record 9)) (record 9)])) == none

end V1

end Core.Remote
