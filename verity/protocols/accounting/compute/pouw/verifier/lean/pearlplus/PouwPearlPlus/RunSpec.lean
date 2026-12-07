/-
Pearl+'s run as a spec: the verifier's two coin sessions, the epoch's salt coin and the sample's, each flipped in
private and opened after what the prover sent before it, the prover's passes and files, and the verifier's last round,
the run's check (`Protocol.protocol`) on the case the verifier holds.
-/
module

public import PouwPearlPlus.Protocol
public import CoreProtocol.ProtocolSpec
meta import PouwPearlPlus.Protocol
meta import CoreProtocol.ProtocolSpec

@[expose] public section

namespace PouwVerifier.PearlPlus.RunSpec

open Lean (Json)
open Flock (V)
open PouwCommit
open Spot.Challenger (LiveCommitment LiveOpening)
open Core (Party Held Message Order Spec Hosted)

/-! The prover's device's functions the spec names, each of canonical JSON `{"commitment", "opening"}` (with
`pass_index` for `PASSES`): `PASSES` gives the run's commitment C, the passes it serves and retains under the salt
coin opened; `EVIDENCE` gives the evidence for the sample's coin opened, and `BLOBS` the files it names, as one
message (`Core.Protocol.frame`). -/

def PASSES : String := "passes"

def EVIDENCE : String := "evidence"

def BLOBS : String := "blobs"

structure Params where
  /-- The epoch of the verifier's two coin sessions. -/
  epoch : Nat
  /-- The salt epoch the passes are of, their manifests' `pass_index`, which the salt coin opens after. -/
  passIndex : Nat
  /-- The number of samples the check takes over the passes' tiles. -/
  samples : Nat

def PARAMS_KEYS : List String := ["epoch", "pass_index", "samples"]

def decodeParams (j : Json) : V Params := do
  unless Protocol.keys? j == some PARAMS_KEYS do throw s!"params: keys are not {", ".intercalate PARAMS_KEYS}"
  pure ⟨← Flock.J.nat j "epoch" "params", ← Flock.J.nat j "pass_index" "params",
    ← Flock.J.nat j "samples" "params"⟩

/-! The places of the order's rounds. -/

def SALT_FLIP : Nat := 0

def SALT_COINS : Nat := 1

def ROOT : Nat := 2

def SALT_OPEN : Nat := 3

def RUN : Nat := 4

def SAMPLE_FLIP : Nat := 5

def SAMPLE_COINS : Nat := 6

def SAMPLE_OPEN : Nat := 7

def EVIDENCE_AT : Nat := 8

def BLOBS_AT : Nat := 9

/-- The fixed operands' root, a SHA-512 digest. -/
def ROOT_BYTES : Nat := 64

/-- The fresh bytes of a one-coin session: its coin, then its hm96 salt, as the challenger takes them. -/
def FRESH : Nat := Spot.Challenger.COIN_BYTES + Spot.Challenger.SALT_BYTES

/-- A live session of one coin, `label` 0, as the verifier holds it once it flipped its fresh bytes. -/
structure Session where
  commitment : LiveCommitment
  coin : ByteArray
  salt : ByteArray

/-- The session of `label` at `epoch` on `fresh`: its commitment's root is its one leaf, a tree of one position. -/
def session (label : String) (epoch : Nat) (fresh : ByteArray) : V Session := do
  let families := [(label, 1)]
  let coin := fresh.extract 0 Spot.Challenger.COIN_BYTES
  let salt := fresh.extract Spot.Challenger.COIN_BYTES FRESH
  let dom ← Spot.Challenger.liveDomain LIVE_SCHEME epoch families
  let root := Flock.FV3.leaf dom 0 LIVE_SCHEME (Spot.Challenger.liveLeaf LIVE_SCHEME coin salt) Flock.Sha512.hash
  pure ⟨⟨LIVE_SCHEME, epoch, families, root⟩, coin, salt⟩

/-- The session's coin opened after `after`. -/
def Session.opening (s : Session) (after : ByteArray) : LiveOpening :=
  ⟨s.commitment.epoch, (s.commitment.families.head?.map (·.1)).getD "", 0, after, s.coin, s.salt, []⟩

def text (j : Json) : V ByteArray := do pure (← Flock.canon j).toUTF8

def saltSession (pp : Params) (held : Held) : V Session := session PouwWindow.SALT pp.epoch (held.bytes SALT_FLIP)

def sampleSession (pp : Params) (held : Held) : V Session := session PouwWindow.DRAW pp.epoch (held.bytes SAMPLE_FLIP)

def NO_SAMPLE : String := "the run's commitment: its passes do not load, so no sample's coin opens after it"

/-- The run's commitment C as the check computes it (`runCommitment`), of the passes the prover sent, loaded under the
salt session's commitment. -/
def runRoot (pp : Params) (held : Held) : V ByteArray := do
  let salt ← saltSession pp held
  let passes : V (List Pass) := do
    let c ← Protocol.commitmentOf (held.bytes RUN)
    c.manifests.mapM fun m => (load (.live salt.commitment) m).mapError (·.reason)
  match passes with
  | .ok ps => pure (runCommitment ps)
  | .error why => throw s!"{NO_SAMPLE}: {why}"

/-- A device function's input: a session's commitment and its opening, as the verifier sent them. -/
def opened (held : Held) (coins opening : Nat) (extra : List (String × Json) := []) : V ByteArray := do
  text (Json.mkObj ([("commitment", ← Core.canonicalJson (held.bytes coins)),
    ("opening", ← Core.canonicalJson (held.bytes opening))] ++ extra))

/-- The verifier's coin record, as the check's params carry it: the sample's coin opened after C, and C. -/
def record (held : Held) : V Json := do
  let c ← Core.canonicalJson (held.bytes SAMPLE_COINS)
  let o ← LiveOpening.ofJson (← Core.canonicalJson (held.bytes SAMPLE_OPEN))
  pure (Json.mkObj [("commitment", .str (Flock.hexOf o.after)),
    ("draw", Json.mkObj [("commitment", c), ("from", .str DRAW_CHALLENGER), ("opening", o.toJson)]),
    ("schema", .str COIN_SCHEMA), ("source", .str (Flock.hexOf o.coin))])

/-- The run's case as the check reads it, from what the verifier holds: the params (the salt session's commitment, the
number of samples and the coin record), the commitment and the evidence the prover sent. -/
def case (pp : Params) (held : Held) : V (ByteArray × ByteArray × ByteArray) := do
  let params ← text (Json.mkObj [("coins", ← Core.canonicalJson (held.bytes SALT_COINS)), ("draws", pp.samples),
    ("record", ← record held)])
  pure (params, held.bytes RUN, held.bytes EVIDENCE_AT)

/-- **The last round.** The check (`Protocol.protocol` on the blobs) accepts the run's `case` and publishes the
statement `x`. -/
def check (pp : Params) (x : Json) (held : Held) (blobs : Array ByteArray) : V Unit := do
  let (params, commitment, evidence) ← case pp held
  Core.Protocol.accepted (Protocol.protocol.answer params commitment evidence blobs) x

/-- A message of the verifier's to the prover that Lean computes whole. -/
def toProver (compute : Held → V ByteArray) : Message ByteArray :=
  { sender := .verifier, receivers := [.prover], size := Core.Protocol.MOST, exact := false,
    compute := fun view => compute view.held }

/-- A message of the prover's to the verifier: its device's function `program` of what `compute` gives. -/
def fromProver (program : String) (compute : Held → V ByteArray) : Message ByteArray :=
  { sender := .prover, receivers := [.verifier], size := Core.Protocol.MOST, exact := false, program := some program,
    compute := fun view => compute view.held }

/-- **Pearl+'s order.** The verifier flips the salt session's coin in private and sends its commitment. The prover
sends the fixed operands' root, its input, and the verifier opens the salt coin after the salt epoch's open root of it
(`epochOpenRoot`). The prover's device serves and retains the passes under that salt and sends the run's commitment C.
The verifier flips the sample session's coin in private, sends its commitment, and opens it after C's root
(`runCommitment`). The prover's device sends the evidence for the sample and then its files, and the verifier's bit is
`check`. -/
def order (pp : Params) (x : Json) : Order ByteArray :=
  .round (.random .verifier [] FRESH) fun _ =>
  .round (toProver fun held => do text (← saltSession pp held).commitment.toJson) fun _ =>
  .round { sender := .prover, receivers := [.verifier], size := ROOT_BYTES, compute := fun view => pure view.given }
    fun _ =>
  .round (toProver fun held => do
    text ((← saltSession pp held).opening (epochOpenRoot (held.bytes ROOT) pp.passIndex)).toJson) fun _ =>
  .round (fromProver PASSES fun held => opened held SALT_COINS SALT_OPEN [("pass_index", pp.passIndex)]) fun _ =>
  .round (.random .verifier [] FRESH) fun _ =>
  .round (toProver fun held => do text (← sampleSession pp held).commitment.toJson) fun _ =>
  .round (toProver fun held => do text ((← sampleSession pp held).opening (← runRoot pp held)).toJson) fun _ =>
  .round (fromProver EVIDENCE fun held => opened held SAMPLE_COINS SAMPLE_OPEN) fun _ =>
  .round (fromProver BLOBS fun held => opened held SAMPLE_COINS SAMPLE_OPEN) fun _ =>
  .last fun view => do check pp x view.held (← Core.Protocol.unframe (view.held.bytes BLOBS_AT))

/-- **Pearl+'s run as a spec**, under the protocol's id: the statement is what the check publishes
(`Core.Protocol.outputs`), and the prover is given the fixed operands' root. -/
def spec : Spec where
  id := Protocol.protocolId
  Params := Params
  Statement := Json
  Input := ByteArray
  parties := [.prover, .verifier]
  order := order

def hosted : Hosted where
  spec := spec
  params := decodeParams
  statement j := pure j
  input b := pure b

/-! A session's commitment is the Python challenger's on the same fresh bytes, and its coin opens under it after what
the verifier names, a salt coin as the passes' load reads it and a sample's coin as the coin record reads it. -/

private def counting (start : Nat) : ByteArray := ⟨(Array.range FRESH).map fun i => ((start + i) % 256).toUInt8⟩

private def rootOf (label : String) (epoch start : Nat) : Option String :=
  (session label epoch (counting start)).toOption.map (Flock.hexOf ·.commitment.root)

#guard rootOf PouwWindow.SALT 0 0 == some ("aeb5318e3d892e0ec1b19842353f549e1590f6b8bf3700a73cfc7949d30f423b" ++
  "8f3a4fc838eeaf0298cd6769fb130b1cf7f59b5ae1462cebb8c7731ae733ef19")
#guard rootOf PouwWindow.DRAW 3 100 == some ("ccbb656b3e96a09c22d89072908f437e825b87947e7e36ac5e0249c543ee1d19" ++
  "9f14f64b21c8753bc0ceb1d9d49e32db8f3143960cb66391a3309a90d06ec56b")

private def AFTER : ByteArray := ⟨Array.replicate 64 7⟩

#guard (do
    let s ← session PouwWindow.SALT 0 (counting 0)
    pure (PouwWindow.saltEpochReason s.commitment, ← Spot.Challenger.liveReason s.commitment (s.opening AFTER)
      PouwWindow.SALT 0 AFTER)).toOption == some (none, none)
private def sampled (s : Session) : CoinRecord :=
  let o := s.opening AFTER
  { commitment := AFTER, source := o.coin
    draw := Json.mkObj [("commitment", s.commitment.toJson), ("from", .str DRAW_CHALLENGER), ("opening", o.toJson)] }

#guard (do pure (drawReason (sampled (← session PouwWindow.DRAW 3 (counting 100))) AFTER)).toOption == some none

#guard (decodeParams (Json.mkObj [("epoch", (1 : Nat))])).toOption.isNone
private def PARAMS : Json := Json.mkObj [("epoch", (1 : Nat)), ("pass_index", (2 : Nat)), ("samples", (3 : Nat))]

#guard (do pure (← decodeParams PARAMS).samples).toOption == some 3

private def TOY : Params := ⟨0, 0, 3⟩

/-- What the verifier holds once the prover sent the run's commitment `run`. -/
private def heldWith (run : String) : Held :=
  #[some ⟨counting 0, 0⟩, none, none, none, some ⟨run.toUTF8, 0⟩]

private def window : String :=
  "{\"dropped\":[],\"record\":{\"format\":\"verity/registration/v2\",\"registered\":[]},\"rounds\":null}"

-- passes that do not load leave no root for the sample's coin to open after: the verifier refuses before it flips it
#guard match runRoot TOY (heldWith "{}") with
  | .error why => why == s!"{NO_SAMPLE}: keys are not manifests, record, window"
  | .ok _ => false
#guard match runRoot TOY (heldWith ("{\"manifests\":[{}],\"record\":\"" ++ String.ofList (List.replicate 128 '0') ++
    "\",\"window\":" ++ window ++ "}")) with
  | .error why => why.startsWith s!"{NO_SAMPLE}: "
  | .ok _ => false

end PouwVerifier.PearlPlus.RunSpec
