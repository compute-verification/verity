module

public import CoreProtocol.Cli
public import CoreProtocol.Profile
public import CoreProtocol.Protocol
import Lean.Data.Json.FromToJson.Basic
meta import CoreProtocol.Cli
meta import CoreProtocol.Profile
meta import CoreProtocol.ProtocolSpec

/-!
A toy protocol that exercises every path of the interface: the `#guard`s below pin its outcomes, and
`core-protocol-example` runs it through `Protocol.main`. It isn't a protocol of Verity's. Its parameters are
`{"k": k}` and its commitment is a 32-byte root, which is its own digest. Its evidence is canonical JSON
`{"drawn": n, "passed": m}`, recording m of n sampled proof blocks passed. It accepts when k units were sampled and all passed,
rejects when one failed, and is undecided when fewer than k were sampled.
-/

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false

namespace Core.Example

open Lean (Json)
open Flock (V)

structure Evidence where
  sampled : Nat
  passed : Nat

def check (k : Nat) (root : ByteArray) (e : Evidence) : Outcome Nat Integrity :=
  if e.passed < e.sampled then .reject s!"{e.sampled - e.passed} of {e.sampled} sampled proof blocks failed"
  else if e.sampled < k then .undecided s!"{e.sampled} of the {k} proof blocks sampled"
  else .accept e.passed
    { programs := #[Flock.hexOf root], prescribed := #[], linked := true, covered := #[],
      levels := #[{ name := "unit", query := none, size := e.sampled, draw := some (.subset k) }],
      delta := ⟨1, 1000000⟩, drawn := #[("unit", e.sampled)] }

private def field (j : Json) (k : String) : V Nat :=
  match j.getObjValAs? Nat k with
  | .ok n => .ok n
  | .error _ => .error s!"{k} is missing or not a natural number"

def protocol : Protocol where
  id := "verity/example/v0"
  Params := Nat
  Commitment := ByteArray
  Evidence := Evidence
  Public := Nat
  Profile := Integrity
  params j := field j "k"
  commitment b := if b.size = 32 then .ok b else .error s!"a root is 32 bytes, not {b.size}"
  evidence b := do
    let j ← canonicalJson b
    pure ⟨← field j "drawn", ← field j "passed"⟩
  digest root := root
  check := check
  publicJson n := Json.mkObj [("passed", Json.num n)]
  profileJson := Integrity.toJson

private def root : ByteArray := ⟨(List.replicate 32 (7 : UInt8)).toArray⟩

private def run (params evidence : String) (commitment : ByteArray := root) : String :=
  match (protocol.answer params.toUTF8 commitment evidence.toUTF8).canonical with
  | .ok s => s
  | .error e => s!"error: {e}"

private def rootHex : String := Flock.hexOf root

#guard run "{\"k\":2}" "{\"drawn\":2,\"passed\":2}" ==
  "{\"commitment\":\"" ++ rootHex ++ "\",\"profile\":{\"covered\":[],\"delta\":\"1/1000000\",\"drawn\":{\"unit\":2}," ++
  "\"levels\":[{\"draw\":{\"subset\":2},\"name\":\"unit\",\"query\":null,\"size\":2}],\"linked\":true,\"prescribed\":[]," ++
  "\"programs\":[\"" ++ rootHex ++ "\"]},\"protocol\":\"verity/example/v0\",\"public\":{\"passed\":2},\"reason\":null," ++
  "\"verdict\":\"accept\"}"
#guard run "{\"k\":2}" "{\"drawn\":2,\"passed\":1}" ==
  "{\"commitment\":\"" ++ rootHex ++ "\",\"profile\":null,\"protocol\":\"verity/example/v0\",\"public\":null," ++
  "\"reason\":\"1 of 2 sampled proof blocks failed\",\"verdict\":\"reject\"}"
#guard run "{\"k\":3}" "{\"drawn\":2,\"passed\":2}" ==
  "{\"commitment\":\"" ++ rootHex ++ "\",\"profile\":null,\"protocol\":\"verity/example/v0\",\"public\":null," ++
  "\"reason\":\"2 of the 3 proof blocks sampled\",\"verdict\":\"undecided\"}"
-- non-canonical parameters, a short root and malformed evidence are rejections, never errors
#guard (protocol.answer "{ \"k\": 2 }".toUTF8 root "{\"drawn\":2,\"passed\":2}".toUTF8).verdict == .reject
#guard (protocol.answer "{\"k\":2}".toUTF8 ByteArray.empty "{\"drawn\":2,\"passed\":2}".toUTF8).digest.isNone
#guard (protocol.answer "{\"k\":2}".toUTF8 root "{\"passed\":2,\"drawn\":2}".toUTF8).reason ==
  some "evidence: not canonical JSON (compact, keys sorted, integers only)"
#guard (protocol.case "{\"commitment\":\"07\",\"evidence\":\"\",\"params\":{\"k\":1}}").reason ==
  some "commitment: a root is 32 bytes, not 1"
#guard (protocol.answer "{}".toUTF8 root "{\"drawn\":2,\"passed\":2}".toUTF8).reason ==
  some "params: k is missing or not a natural number"
#guard (protocol.case "not json").reason.map (·.startsWith "case: not JSON") == some true
-- a character outside printable ASCII is canonical escaped, in lowercase hex, and refused as a raw byte or otherwise spelt
#guard (protocol.answer "{\"k\":2}".toUTF8 root "{\"drawn\":2,\"passed\":2,\"x\":\"d\\u00e9\"}".toUTF8).verdict == .accept
#guard (protocol.answer "{\"k\":2}".toUTF8 root "{\"drawn\":2,\"d\\u007f\":1,\"passed\":2}".toUTF8).verdict == .accept
#guard (protocol.answer "{\"k\":2}".toUTF8 root "{\"drawn\":2,\"passed\":2,\"x\":\"\\ud83d\\ude00\"}".toUTF8).verdict == .accept
#guard (protocol.answer "{\"k\":2}".toUTF8 root "{\"drawn\":2,\"passed\":2,\"x\":\"dé\"}".toUTF8).reason ==
  some "evidence: not ASCII without DEL (a byte at or above 0x7f)"
#guard (protocol.answer "{\"k\":2}".toUTF8 root "{\"drawn\":2,\"passed\":2,\"x\":\"\x7f\"}".toUTF8).reason ==
  some "evidence: not ASCII without DEL (a byte at or above 0x7f)"
#guard (protocol.answer "{\"k\":2}".toUTF8 root "{\"drawn\":2,\"passed\":2,\"x\":\"d\\u00E9\"}".toUTF8).reason ==
  some "evidence: not canonical JSON (compact, keys sorted, integers only)"
#guard (protocol.answer "{\"k\":2}".toUTF8 root "{\"drawn\":2,\"passed\":2,\"x\":\"\\u007e\"}".toUTF8).reason ==
  some "evidence: not canonical JSON (compact, keys sorted, integers only)"
#guard (protocol.answer "{\"k\":2,\"x\":\"dé\"}".toUTF8 root "{\"drawn\":2,\"passed\":2}".toUTF8).reason ==
  some "params: not ASCII without DEL (a byte at or above 0x7f)"
-- an outcome's reason is free text, escaped as any string is
private def freeReason : Answer :=
  { protocol := "p", verdict := .reject, reason := some "Δ ≥ 1", digest := none, published := none, profile := none }
#guard freeReason.canonical.toOption == some ("{\"commitment\":null,\"profile\":null,\"protocol\":\"p\"," ++
  "\"public\":null,\"reason\":\"\\u0394 \\u2265 1\",\"verdict\":\"reject\"}")

private def reread (params evidence : String) : String :=
  let go : V String := do
    let b ← Answer.ofJson (protocol.answer params.toUTF8 root evidence.toUTF8).toJson
    if let some p := b.profile then
      if (← Flock.canon (← Integrity.ofJson p).toJson) != (← Flock.canon p) then throw "the profile did not read back"
    b.canonical
  match go with
  | .ok s => s
  | .error e => s!"error: {e}"

private def readsBack : Outcome Nat Integrity → Bool
  | .accept _ p => match Integrity.ofJson p.toJson with
    | .ok q => decide (q = p)
    | .error _ => false
  | _ => false

private def refusal (s : String) : String :=
  match Json.parse s with
  | .ok j => match Answer.ofJson j with
    | .ok _ => "accepted"
    | .error e => e
  | .error e => e

private def profileRefusal (s : String) : String :=
  match Json.parse s with
  | .ok j => match Integrity.ofJson j with
    | .ok _ => "accepted"
    | .error e => e
  | .error e => e

-- each outcome's answer, and the accept's profile, read back to the same canonical JSON
#guard reread "{\"k\":2}" "{\"drawn\":2,\"passed\":2}" == run "{\"k\":2}" "{\"drawn\":2,\"passed\":2}"
#guard reread "{\"k\":2}" "{\"drawn\":2,\"passed\":1}" == run "{\"k\":2}" "{\"drawn\":2,\"passed\":1}"
#guard reread "{\"k\":3}" "{\"drawn\":2,\"passed\":2}" == run "{\"k\":3}" "{\"drawn\":2,\"passed\":2}"
#guard readsBack (check 2 root ⟨2, 2⟩)
-- the shapes `answer` never returns, and the spellings `toJson` never writes, are refused
#guard refusal "{\"commitment\":null,\"profile\":null,\"protocol\":\"p\",\"public\":null,\"reason\":\"r\",\"verdict\":\"accept\"}" ==
  "answer: an accept has no reason, and both its public outputs and its profile"
#guard refusal "{\"commitment\":null,\"profile\":{},\"protocol\":\"p\",\"public\":null,\"reason\":\"r\",\"verdict\":\"reject\"}" ==
  "answer: a reject has a reason, and neither public outputs nor a profile"
#guard refusal "{\"commitment\":\"0A\",\"profile\":null,\"protocol\":\"p\",\"public\":null,\"reason\":\"r\",\"verdict\":\"reject\"}" !=
  "accepted"
#guard refusal "{\"commitment\":null,\"extra\":1,\"profile\":null,\"protocol\":\"p\",\"public\":null,\"reason\":\"r\",\"verdict\":\"reject\"}" ==
  "answer: not in the form Answer.toJson writes"
#guard refusal "{\"commitment\":null,\"profile\":null,\"protocol\":\"p\",\"public\":null,\"reason\":\"r\",\"verdict\":\"maybe\"}" ==
  "answer.verdict: not accept, reject or undecided"
#guard profileRefusal ("{\"covered\":[],\"delta\":\"2/4\",\"drawn\":{},\"levels\":[],\"linked\":true,\"prescribed\":[]," ++
  "\"programs\":[]}") == "profile.delta: \"2/4\" is not in lowest terms"
#guard profileRefusal ("{\"covered\":[],\"delta\":\"1\",\"drawn\":{},\"levels\":[],\"linked\":true,\"prescribed\":[\"b\",\"a\"]," ++
  "\"programs\":[]}") == "profile: not in the form toJson writes"
#guard profileRefusal ("{\"covered\":[],\"delta\":\"1\",\"drawn\":{\"x\":1},\"levels\":[],\"linked\":true,\"prescribed\":[]," ++
  "\"programs\":[]}") == "profile: not in the form toJson writes"

/-! The example protocol's spec: its honest run ends as the protocol's answer does, on the statement that says what
the answer publishes. -/

private def specRoot : ByteArray := ⟨(List.replicate 32 (7 : UInt8)).toArray⟩

private def published (params evidence : String) (commitment : ByteArray := specRoot) : Json :=
  Protocol.outputs (protocol.answer params.toUTF8 commitment evidence.toUTF8)

private def specRun (params evidence : String) (commitment : ByteArray := specRoot)
    (x : Json := published params evidence commitment) : Bool × List String :=
  let run := protocol.spec.honest params.toUTF8 x (Party.given { commitment, evidence := evidence.toUTF8 })
    (fun _ i => { now := i }) 8
  (run.bit, run.refusals.toList.map (·.reason))

#guard specRun "{\"k\":2}" "{\"drawn\":2,\"passed\":2}" == (true, [])
#guard specRun "{\"k\":2}" "{\"drawn\":2,\"passed\":1}" ==
  (false, ["verity/example/v0: reject: 1 of 2 sampled proof blocks failed"])
#guard specRun "{\"k\":3}" "{\"drawn\":2,\"passed\":2}" ==
  (false, ["verity/example/v0: undecided: 2 of the 3 proof blocks sampled"])
#guard specRun "{\"k\":2}" "{\"drawn\":2,\"passed\":2}" ⟨#[7]⟩ ==
  (false, ["verity/example/v0: reject: commitment: a root is 32 bytes, not 1"])
-- parameters that are not canonical JSON are the protocol's refusal, and so the run's
#guard specRun "{\"k\": 2}" "{\"drawn\":2,\"passed\":2}" ==
  (false, [Protocol.refusal (protocol.answer "{\"k\": 2}".toUTF8 specRoot "{\"drawn\":2,\"passed\":2}".toUTF8)])
-- an accepted check that publishes something other than the statement is no accept
#guard specRun "{\"k\":2}" "{\"drawn\":3,\"passed\":3}" specRoot (published "{\"k\":2}" "{\"drawn\":2,\"passed\":2}") ==
  (false, [s!"verity/example/v0: {Protocol.OUTPUTS}"])
#guard (specRun "{\"k\":2}" "{\"drawn\":2,\"passed\":2}" specRoot .null).1 == false

#guard Hosted.answer [protocol.hosted] "{\"ask\":\"parties\",\"spec\":\"verity/example/v0\"}" ==
  "[\"prover\",\"verifier\"]"
#guard ((Protocol.given (Protocol.frame #[⟨#[7, 7]⟩, "{}".toUTF8, ⟨#[9]⟩])).toOption.map
  fun g => (g.commitment.data, g.evidence.data, g.blobs.map (·.data))) == some (#[7, 7], "{}".toUTF8.data, #[#[9]])
#guard (Protocol.given (Protocol.frame #[⟨#[7, 7]⟩])).toOption.isNone
#guard ((Protocol.unframe (Protocol.frame #[⟨#[1, 2]⟩, .empty, ⟨#[3]⟩])).toOption.map (·.map (·.data))) ==
  some #[#[1, 2], #[], #[3]]
#guard (Protocol.unframe ⟨#[0, 0, 0, 0, 0, 0, 0, 2, 1]⟩).toOption.isNone
#guard (Protocol.unframe ⟨#[0, 0, 0]⟩).toOption.isNone

/-! The example with live coins: over `n` units, its evidence `{"coins": HEX, "passed": 0 | 1, "unit": i}` records
the one coin its unit was sampled at, and the check at a coin holds the unit to it. Its spec has the verifier flip the
coin once it holds the root. -/

structure AtCoin where
  coins : ByteArray
  unit : Nat
  passed : Nat

def NOT_SAMPLED : String := "the unit is not the one the coin samples"

def checkAt (n : Nat) (root : ByteArray) (ξ : ByteArray) (e : AtCoin) : Outcome Nat Integrity :=
  if ξ.size != 1 || e.unit != (ξ.get! 0).toNat % n then .reject NOT_SAMPLED
  else if e.passed == 0 then .reject s!"unit {e.unit} failed"
  else .accept e.unit
    { programs := #[Flock.hexOf root], prescribed := #[], linked := true, covered := #[],
      levels := #[{ name := "unit", query := none, size := n, draw := some (.subset 1) }],
      delta := ⟨1, 2⟩, drawn := #[("unit", 1)] }

def sampled : Protocol where
  id := "verity/example/sampled/v0"
  Params := Nat
  Commitment := ByteArray
  Evidence := AtCoin
  Public := Nat
  Profile := Integrity
  params j := field j "units"
  commitment b := if b.size = 32 then .ok b else .error s!"a root is 32 bytes, not {b.size}"
  evidence b := do
    let j ← canonicalJson b
    pure ⟨← Flock.unhex (← Flock.J.str j "coins" "evidence"), ← field j "unit", ← field j "passed"⟩
  digest root := root
  check n root e := atCoins (pure e.coins) (fun ξ => checkAt n root ξ e)
  publicJson n := Json.mkObj [("unit", Json.num n)]
  profileJson := Integrity.toJson

def live : Live sampled where
  Coins := ByteArray
  coins _ _ e := pure e.coins
  checkAt := checkAt
  factors _ _ _ := rfl

/-- One coin, whatever the root. -/
def liveSpec : Spec := sampled.liveSpec live (fun _ _ => 1) id

def liveHosted : Hosted := sampled.hostedLiveSpec live (fun _ _ => 1) id

/-- The honest prover's evidence at the coin `ξ`, over `n` units: the unit it samples, which passed where `passed`. -/
private def answerAt (n : Nat) (passed : Nat) (ξ : ByteArray) : V ByteArray :=
  pure s!"\{\"coins\":\"{Flock.hexOf ξ}\",\"passed\":{passed},\"unit\":{(ξ.get! 0).toNat % n}}".toUTF8

private def liveRun (evidence : ByteArray → V ByteArray) (coin : UInt8 := 5) : Bool × List String :=
  let device : Party → Nat → Capabilities := fun _ i =>
    { now := i, randomness := fun n => some ⟨Array.replicate n coin⟩,
      program := fun id name ξ =>
        if name == Protocol.EVIDENCE then evidence ξ else throw (programRefusal id name) }
  let run := liveSpec.honest "{\"units\":3}".toUTF8 () (Party.given specRoot) device 12
  (run.bit, run.refusals.toList.map (·.reason))

#guard liveSpec.id == "verity/example/sampled/v0/live"
-- the verifier's coin is 5, so over 3 units the unit is 2
#guard liveRun (answerAt 3 1) == (true, [])
#guard liveRun (answerAt 3 0) == (false, ["verity/example/sampled/v0: reject: unit 2 failed"])
-- evidence fixed before the coin, for the unit another coin samples, is refused at the verifier's coin
#guard liveRun (fun _ => answerAt 3 1 ⟨#[4]⟩) == (false, [s!"verity/example/sampled/v0: reject: {NOT_SAMPLED}"])
#guard liveRun (fun _ => answerAt 3 1 ⟨#[4]⟩) 4 == (true, [])
-- the coins the evidence records are not read: the check is at the coin the verifier flipped
#guard liveRun (fun _ => pure "{\"coins\":\"04\",\"passed\":1,\"unit\":2}".toUTF8) == (true, [])
-- the record of that run is refused where the check reads the coins from it
#guard (sampled.answer "{\"units\":3}".toUTF8 specRoot "{\"coins\":\"04\",\"passed\":1,\"unit\":2}".toUTF8).reason ==
  some NOT_SAMPLED

end Core.Example
