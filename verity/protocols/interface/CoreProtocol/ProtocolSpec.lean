/-
A protocol of the older interface (`Core.Protocol`) as a spec: the prover sends the commitment and then the evidence,
and the verifier's last round is the protocol's check. Where the check reads live coins (`Core.Live`), the verifier
flips them once it holds the commitment, and the evidence follows them. The rounds that produce the evidence are not
in it.
-/
module

public import CoreProtocol.Live
public import CoreProtocol.Host
public import Base.Bytes

@[expose] public section

namespace Core

open Lean (Json)
open Flock (V)

namespace Protocol

/-- The most bytes a commitment, the evidence, or the blobs together may be. -/
def MOST : Nat := 2 ^ 40

/-- Why the last round refuses: the answer's verdict and its reason. -/
def refusal (a : Answer) : String := s!"{a.protocol}: {a.verdict.name}: {a.reason.getD ""}"

/-- What an answer gives beside its verdict, as a run's statement states it. -/
def outputs (a : Answer) : Json :=
  Json.mkObj [("profile", a.profile.getD .null), ("public", a.published.getD .null)]

def OUTPUTS : String := "the check accepts, and what it publishes is not the statement"

/-- The last round's check: `a` accepts, and what it publishes is the statement `x`. An undecided answer is no
accept. -/
def accepted (a : Answer) (x : Json) : V Unit := do
  if a.verdict != .accept then throw (refusal a)
  if (← Flock.canon (outputs a)) != (← Flock.canon x) then throw s!"{a.protocol}: {OUTPUTS}"

def FRAME : String := "blobs: not each after its length in 8 bytes"

/-- Byte strings as one: each after its length, 8 bytes, the most significant first. -/
def frame (blobs : Array ByteArray) : ByteArray :=
  blobs.foldl (fun out b => out ++ Flock.be64 b.size.toUInt64 ++ b) .empty

def unframe (bytes : ByteArray) : V (Array ByteArray) := do
  let mut out := #[]
  let mut i := 0
  for _ in [0:bytes.size] do
    if i == bytes.size then break
    if bytes.size < i + 8 then throw FRAME
    let n := (bytes.extract i (i + 8)).foldl (fun n b => n * 256 + b.toNat) 0
    if bytes.size < i + 8 + n then throw FRAME
    out := out.push (bytes.extract (i + 8) (i + 8 + n))
    i := i + 8 + n
  pure out

/-- A check as a last round reads it: the parameters, the commitment, the coins, the evidence and the blobs. -/
abbrev Check := ByteArray → ByteArray → ByteArray → ByteArray → Array ByteArray → Answer

/-- A message of the prover's to the verifier, of no fixed length. -/
def sent {W : Type} (compute : W → V ByteArray) (program : Option String := none) : Message W :=
  { sender := .prover, receivers := [.verifier], size := MOST, exact := false, program,
    compute := fun view => compute view.given }

/-- The rounds after the evidence: the blobs, where the check reads any, and the verifier's bit, `check` of them. -/
def ending {W : Type} (blobs : Option (Message W)) (check : Array ByteArray → V Unit) : Order W :=
  match blobs with
  | some message => .round message fun framed => .last fun _ => do check (← unframe (framed.getD .empty))
  | none => .last fun _ => check #[]

/-- What the prover is given in a check's spec. -/
structure Given where
  commitment : ByteArray
  evidence : ByteArray
  blobs : Array ByteArray := #[]

/-- **The spec of a check on the statement type `X`.** The parameters are the protocol's, as canonical JSON. The
prover sends the commitment, the evidence, and where `blobs` holds the blobs as one message; the verifier's bit is 1
where `holds` accepts the parameters, the statement, the commitment, the evidence and the blobs. -/
def stated (id : String) (X : Type) (blobs : Bool)
    (holds : ByteArray → X → ByteArray → ByteArray → Array ByteArray → V Unit) : Spec where
  id := id
  Params := ByteArray
  Statement := X
  Input := Given
  parties := [.prover, .verifier]
  order pp x :=
    .round (sent fun g => pure g.commitment) fun commitment =>
    .round (sent fun g => pure g.evidence) fun evidence =>
    ending (if blobs then some (sent fun g => pure (frame g.blobs)) else none) fun bs =>
      holds pp x (commitment.getD .empty) (evidence.getD .empty) bs

/-- **The spec of a check** (`stated`): the statement is what the check publishes (`outputs`), and the verifier's bit
is 1 where `check` accepts and publishes the statement. -/
def checked (id : String) (check : Check) (blobs : Bool) : Spec :=
  stated id Json blobs fun pp x c e bs => accepted (check pp c .empty e bs) x

/-- The device's function that gives the prover's evidence from the coins, and the one that gives its blobs. -/
def EVIDENCE : String := "evidence"

def BLOBS : String := "blobs"

/-- **The spec of a check at live coins.** The prover sends the commitment, which it is given. The verifier then
flips `coins pp commitment` fresh bytes and sends them. The prover's device answers them with the evidence
(`EVIDENCE`), and where `blobs` holds with the blobs as one message (`BLOBS`). The verifier's bit is 1 where `check`
accepts at those coins. It has no statement: what such a check publishes may depend on the coins. -/
def live (id : String) (coins : ByteArray → ByteArray → Nat) (check : Check) (blobs : Bool) : Spec where
  id := id
  Params := ByteArray
  Statement := Unit
  Input := ByteArray
  parties := [.prover, .verifier]
  order pp _ :=
    .round (sent pure) fun commitment =>
    let c := commitment.getD .empty
    .round (.random .verifier [.prover] (coins pp c)) fun flipped =>
    let ξ := flipped.getD .empty
    .round (sent (fun _ => pure ξ) (some EVIDENCE)) fun evidence =>
    ending (if blobs then some (sent (fun _ => pure ξ) (some BLOBS)) else none) fun bs =>
      let a := check pp c ξ (evidence.getD .empty) bs
      if a.verdict == .accept then pure () else throw (refusal a)

/-- **A protocol's spec** (`checked`). -/
def spec (P : Protocol) : Spec := checked P.id (fun pp c _ e _ => P.answer pp c e) false

/-- The id of a protocol's spec at live coins. -/
def LIVE (id : String) : String := s!"{id}/live"

/-- **A live protocol's spec** (`live`), under the id `LIVE` of the protocol's: the last round is the protocol's
answer at the coins the verifier drew (`answerAt`), read by `ofBytes`. -/
def liveSpec (P : Protocol) (L : Live P) (coins : ByteArray → ByteArray → Nat) (ofBytes : ByteArray → L.Coins) : Spec :=
  live (LIVE P.id) coins (fun pp c ξ e _ => P.answerAt L pp c (ofBytes ξ) e) false

/-- The prover's input from its text, `{"commitment": HEX, "evidence": HEX}`, with `"blobs": [HEX, ...]` where it
has any. -/
def given (bytes : ByteArray) : V Given := do
  let text ← (String.fromUTF8? bytes).elim (throw "input: it is not UTF-8") pure
  let j ← Flock.JsonParse.parse text
  let blobs ← match j.getObjVal? "blobs" with
    | .ok (.arr bs) => bs.mapM fun b => do Flock.unhex (← Flock.J.asStr b "input.blobs")
    | .ok _ => throw "input.blobs: not a list of hex strings"
    | .error _ => pure #[]
  pure { commitment := ← Flock.unhex (← Flock.J.str j "commitment" "input"),
         evidence := ← Flock.unhex (← Flock.J.str j "evidence" "input"), blobs }

/-- A check's spec with its texts: the parameters are the protocol's JSON, and the statement is `outputs`' JSON. -/
def hostedChecked (id : String) (check : Check) (blobs : Bool) : Hosted where
  spec := checked id check blobs
  params j := do pure (← Flock.canon j).toUTF8
  statement j := pure j
  input := given

/-- A live check's spec with its texts: the statement is `null`, and the prover's input is the commitment's bytes. -/
def hostedLive (id : String) (coins : ByteArray → ByteArray → Nat) (check : Check) (blobs : Bool) : Hosted where
  spec := live id coins check blobs
  params j := do pure (← Flock.canon j).toUTF8
  statement _ := pure ()
  input := pure

def hosted (P : Protocol) : Hosted := hostedChecked P.id (fun pp c _ e _ => P.answer pp c e) false

def hostedLiveSpec (P : Protocol) (L : Live P) (coins : ByteArray → ByteArray → Nat) (ofBytes : ByteArray → L.Coins) :
    Hosted :=
  hostedLive (LIVE P.id) coins (fun pp c ξ e _ => P.answerAt L pp c (ofBytes ξ) e) false

end Protocol

end Core
