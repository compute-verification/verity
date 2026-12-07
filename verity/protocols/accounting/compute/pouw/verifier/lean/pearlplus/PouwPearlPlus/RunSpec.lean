/-
Pearl+'s run as two specs, each with one coin session of the verifier's, flipped in private and opened after what the
prover sent before it. The salt's (`salt`) opens the execution phase: the salt coin, opened after the fixed operands'
root. The run's (`spec`) closes it, on the salt session's commitment as a parameter: the passes the prover served
under the salt, the sample's coin, opened after the run's commitment, the prover's claim of which opened tiles are over
their inert-work bound, one run of `over(matmul)` on the matrix multiplications the sample touches
(`MatmulSpec.over`), and the verifier's last round, which publishes the run's credit at the claim.
-/
module

public import PouwPearlPlus.Protocol
public import PouwPearlPlus.MatmulSpec
public import CoreProtocol.ProtocolSpec
meta import PouwPearlPlus.Protocol
meta import PouwPearlPlus.MatmulSpec
meta import CoreProtocol.ProtocolSpec

@[expose] public section

namespace PouwVerifier.PearlPlus.RunSpec

open Lean (Json)
open Flock (V)
open PouwCommit
open Spot.Challenger (LiveCommitment LiveOpening)
open Core (Party Held Message Order Spec Hosted)

/-! The prover's device's functions the run's spec names, each of canonical JSON. `PASSES`, of the salt session's
`{"commitment"}`, gives the run's commitment C: the passes it served and retained under that session's coin. `OVER`,
of `{"tiles": [[pass, position, tile], …]}`, the tiles the sample opens with each one's matrix multiplication, gives
`{"over": [[pass, tile], …]}`, those of them over their inert-work bound. -/

def PASSES : String := "passes"

def OVER : String := "over"

/-- The salt's parameters. -/
structure SaltParams where
  /-- The epoch of the salt session. -/
  epoch : Nat
  /-- The salt epoch the passes are of, their manifests' `pass_index`, which the salt coin opens after. -/
  passIndex : Nat

def SALT_KEYS : List String := ["epoch", "pass_index"]

def decodeSalt (j : Json) : V SaltParams := do
  unless Protocol.keys? j == some SALT_KEYS do throw s!"params: keys are not {", ".intercalate SALT_KEYS}"
  pure ⟨← Flock.J.nat j "epoch" "params", ← Flock.J.nat j "pass_index" "params"⟩

/-- The run's parameters. -/
structure Params where
  /-- The salt session's commitment: the verifier's own, which it sent in the salt's run. -/
  coins : LiveCommitment
  /-- The epoch of the sample session. -/
  epoch : Nat
  /-- The number of samples the check takes over the passes' tiles. -/
  samples : Nat

def PARAMS_KEYS : List String := ["coins", "epoch", "samples"]

def decodeParams (j : Json) : V Params := do
  unless Protocol.keys? j == some PARAMS_KEYS do throw s!"params: keys are not {", ".intercalate PARAMS_KEYS}"
  pure ⟨← LiveCommitment.ofJson (← Flock.J.get j "coins" "params"), ← Flock.J.nat j "epoch" "params",
    ← Flock.J.nat j "samples" "params"⟩

/-! The places of the salt's rounds. -/

def SALT_FLIP : Nat := 0

def SALT_COINS : Nat := 1

def ROOT : Nat := 2

def SALT_OPEN : Nat := 3

/-! The places of the run's rounds. -/

def RUN : Nat := 0

def SAMPLE_FLIP : Nat := 1

def SAMPLE_COINS : Nat := 2

def SAMPLE_OPEN : Nat := 3

def CLAIMS : Nat := 4

def MATMULS : Nat := 5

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

def saltSession (pp : SaltParams) (held : Held) : V Session :=
  session PouwWindow.SALT pp.epoch (held.bytes SALT_FLIP)

def sampleSession (pp : Params) (held : Held) : V Session := session PouwWindow.DRAW pp.epoch (held.bytes SAMPLE_FLIP)

def NO_SAMPLE : String := "the run's commitment: its passes do not load, so no sample's coin opens after it"

/-- The run's commitment C as the check computes it (`runCommitment`), of the passes the prover sent, loaded under the
salt session's commitment. -/
def runRoot (pp : Params) (held : Held) : V ByteArray := do
  let passes : V (List Pass) := do
    let c ← Protocol.commitmentOf (held.bytes RUN)
    c.manifests.mapM fun m => (load (.live pp.coins) m).mapError (·.reason)
  match passes with
  | .ok ps => pure (runCommitment ps)
  | .error why => throw s!"{NO_SAMPLE}: {why}"

/-- The verifier's coin record, as the check's params carry it: the sample's coin opened after C, and C, from the sample
session's commitment and its opening as the verifier sent them. -/
def record (coins opening : ByteArray) : V Json := do
  let c ← Core.canonicalJson coins
  let o ← LiveOpening.ofJson (← Core.canonicalJson opening)
  pure (Json.mkObj [("commitment", .str (Flock.hexOf o.after)),
    ("draw", Json.mkObj [("commitment", c), ("from", .str DRAW_CHALLENGER), ("opening", o.toJson)]),
    ("schema", .str COIN_SCHEMA), ("source", .str (Flock.hexOf o.coin))])

/-- The params the check reads (the salt session's commitment, the number of samples and the coin record). -/
def paramsText (pp : Params) (coins opening : ByteArray) : V ByteArray := do
  text (Json.mkObj [("coins", pp.coins.toJson), ("draws", pp.samples), ("record", ← record coins opening)])

/-- The run's case as a list's entry reads it, from what the verifier holds: the params, the commitment the prover
sent, and no evidence, which the run has no message of: its files are its matrix multiplications' runs'. -/
def case (pp : Params) (held : Held) : V (ByteArray × ByteArray × ByteArray) := do
  pure (← paramsText pp (held.bytes SAMPLE_COINS) (held.bytes SAMPLE_OPEN), held.bytes RUN, .empty)

/-- A refusal of the run's, in the check's form (`Core.Protocol.refusal`). -/
def refused (why : String) : String := s!"{Protocol.protocolId}: reject: {why}"

/-- The check's params, the commitment and the plan (`plan`: the passes loaded and tied, the coin record held to C,
and the tiles the sample opens), from the run's commitment and the sample session's commitment and opening. -/
def planOf (pp : Params) (run coins opening : ByteArray) : V (Protocol.Params × Protocol.Commitment × Plan) := do
  let p ← (do Protocol.paramsOf (← Core.canonicalJson (← paramsText pp coins opening))).mapError (refused s!"params: {·}")
  let c ← (Protocol.commitmentOf run).mapError (refused s!"commitment: {·}")
  match plan (Protocol.inputOf p c) with
  | .ok pl => pure (p, c, pl)
  | .error r => throw (refused r.reason)

/-- Each tile the plan opens, with its matrix multiplication's position: none where its pass does not number it. -/
def placed (pl : Plan) : List (Nat × Nat × Option Nat) :=
  pl.todo.map fun (i, tid) => (i, tid, ((pl.passes.getD i default).tile? tid).map (·.1))

/-- The device function `OVER`'s input. -/
def asked (pl : Plan) : V ByteArray :=
  text (Json.mkObj [("tiles", .arr ((placed pl).filterMap fun (i, tid, pos) =>
    pos.map fun pos => Json.arr #[(i : Nat), (pos : Nat), (tid : Nat)]).toArray)])

def CLAIMED : String := "claims: not {\"over\": [[pass, tile], …]} in canonical JSON"

def UNOPENED (i tid : Nat) : String := s!"claims: pass {i} tile {tid} is no tile the sample opens"

/-- The prover's claim: the tiles the sample opens that are over their inert-work bound, each (pass, tile). -/
def claimsOf (pl : Plan) (bytes : ByteArray) : V (List (Nat × Nat)) := do
  let j ← (Core.canonicalJson bytes).mapError fun _ => CLAIMED
  unless Protocol.keys? j == some ["over"] do throw CLAIMED
  let some (.arr xs) := get? j "over" | throw CLAIMED
  let pairs ← xs.toList.mapM fun x => match x with
    | .arr #[i, tid] => match i.getNat?.toOption, tid.getNat?.toOption with
      | some i, some tid => pure (i, tid)
      | _, _ => throw CLAIMED
    | _ => throw CLAIMED
  match pairs.find? (!pl.todo.contains ·) with
  | some (i, tid) => throw (UNOPENED i tid)
  | none => pure pairs

/-- **The matrix multiplications the sample touches**, as `over(matmul)`'s members: for each (pass, position) among the
plan's tiles in their order, the pass's manifest and the pass, the position, its tiles each once, and those of them
the claim says are over their bound. -/
def members (c : Protocol.Commitment) (pl : Plan) (claims : List (Nat × Nat)) : List MatmulSpec.Statement :=
  let tiles := (placed pl).filterMap fun (i, tid, pos) => pos.map fun pos => (i, pos, tid)
  (tiles.map fun (i, pos, _) => (i, pos)).eraseDups.map fun (i, pos) =>
    let ts := (tiles.filterMap fun (j, q, tid) => if j == i && q == pos then some tid else none).eraseDups
    { manifest := c.manifests.getD i .null, pass := pl.passes.getD i default, position := pos, tiles := ts,
      over := ts.filter fun tid => claims.contains (i, tid) }

def MATMULS_REJECTED : String := "matmuls: a matrix multiplication's run is rejected"

def UNPLACED (i tid : Nat) : String :=
  s!"pass {i} tile {tid}: tile does not match the verifier's own enumeration"

/-- What the run publishes (`Core.Protocol.outputs` of the check's answer): the credit at X_O, the samples on tiles the
claim says are over their bound, and the profile. -/
def outputs (p : Protocol.Params) (pl : Plan) (claims : List (Nat × Nat)) : Json :=
  let credit := creditAtAssumption pl.passes p.draws (pl.picks.countP claims.contains) DELTA
  Json.mkObj [("profile", Protocol.profileJson { draws := p.draws, drawn := pl.drawn, passes := pl.passes.length }),
    ("public", Protocol.publicJson credit)]

/-- **The last round.** The run of `over(matmul)` ended with accept, the plan numbers each tile it opens, and what the
run publishes at the claim is the statement `x`. -/
def check (p : Protocol.Params) (pl : Plan) (claims : List (Nat × Nat)) (x : Json) (held : Held) : V Unit := do
  unless held.bytes MATMULS == Core.ACCEPT do throw MATMULS_REJECTED
  if let some (i, tid, _) := (placed pl).find? (·.2.2.isNone) then throw (refused (UNPLACED i tid))
  if (← Flock.canon (outputs p pl claims)) != (← Flock.canon x) then
    throw s!"{Protocol.protocolId}: {Core.Protocol.OUTPUTS}"

/-- A message of the verifier's to the prover that Lean computes whole. -/
def toProver {W : Type} (compute : Held → V ByteArray) : Message W :=
  { sender := .verifier, receivers := [.prover], size := Core.Protocol.MOST, exact := false,
    compute := fun view => compute view.held }

/-- A message of the prover's to the verifier: its device's function `program` of what `compute` gives. -/
def fromProver {W : Type} (program : String) (compute : Held → V ByteArray) : Message W :=
  { sender := .prover, receivers := [.verifier], size := Core.Protocol.MOST, exact := false, program := some program,
    compute := fun view => compute view.held }

/-- **The salt's order.** The verifier flips the salt session's coin in private and sends its commitment. The prover
sends the fixed operands' root, its input, and the verifier opens the salt coin after the salt epoch's open root of it
(`epochOpenRoot`). The verifier's bit is accept: the loop holds each message to the order. -/
def saltOrder (pp : SaltParams) : Order ByteArray :=
  .round (.random .verifier [] FRESH) fun _ =>
  .round (toProver fun held => do text (← saltSession pp held).commitment.toJson) fun _ =>
  .round { sender := .prover, receivers := [.verifier], size := ROOT_BYTES, compute := fun view => pure view.given }
    fun _ =>
  .round (toProver fun held => do
    text ((← saltSession pp held).opening (epochOpenRoot (held.bytes ROOT) pp.passIndex)).toJson) fun _ =>
  .last fun _ => pure ()

def SALT_ID : String := s!"{Protocol.protocolId}/salt"

/-- **The salt's run as a spec**: it has no statement, and the prover is given the fixed operands' root. The prover's
device serves the execution phase's passes under the coin it opens. -/
def salt : Spec where
  id := SALT_ID
  Params := SaltParams
  Statement := Unit
  Input := ByteArray
  parties := [.prover, .verifier]
  order pp _ := saltOrder pp

def saltHosted : Hosted where
  spec := salt
  params := decodeSalt
  statement _ := pure ()
  input b := pure b

/-- **The run's order.** The prover's device sends the run's commitment C, of the passes it served and retained under
the salt session's coin. The verifier flips the sample session's coin in private, sends its commitment, and opens it
after C's root (`runCommitment`). The prover's device claims which tiles the sample opens are over their inert-work
bound (`OVER`). Then one run of `over(matmul)` on the matrix multiplications the sample touches (`members`), and the
verifier's bit is `check`. Where no plan stands, the last round follows the opening and refuses with the plan's
reason. -/
def order (pp : Params) (x : Json) : Order Unit :=
  .round (fromProver PASSES fun _ => text (Json.mkObj [("commitment", pp.coins.toJson)])) fun run =>
  .round (.random .verifier [] FRESH) fun _ =>
  .round (toProver fun held => do text (← sampleSession pp held).commitment.toJson) fun coins =>
  .round (toProver fun held => do text ((← sampleSession pp held).opening (← runRoot pp held)).toJson) fun opening =>
  match planOf pp (run.getD .empty) (coins.getD .empty) (opening.getD .empty) with
  | .error why => .last fun _ => throw why
  | .ok (p, c, pl) =>
    .round (fromProver OVER fun _ => asked pl) fun claimed =>
    match claimsOf pl (claimed.getD .empty) with
    | .error why => .last fun _ => throw why
    | .ok claims =>
      MatmulSpec.over.run () (members c pl claims) (fun _ _ => ()) <|
      .last fun view => check p pl claims x view.held

/-- **Pearl+'s run as a spec**, under the protocol's id, on the salt session whose commitment its parameters hold: the
statement is what the check publishes (`Core.Protocol.outputs`), and the prover is given nothing. -/
def spec : Spec where
  id := Protocol.protocolId
  Params := Params
  Statement := Json
  Input := Unit
  parties := [.prover, .verifier]
  order := order

def hosted : Hosted where
  spec := spec
  params := decodeParams
  statement j := pure j
  input _ := pure ()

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

#guard (do pure (← decodeSalt (Json.mkObj [("epoch", (1 : Nat)), ("pass_index", (2 : Nat))])).passIndex).toOption ==
  some 2
#guard (decodeSalt (Json.mkObj [("epoch", (1 : Nat))])).toOption.isNone
#guard (decodeParams (Json.mkObj [("epoch", (1 : Nat)), ("samples", (3 : Nat))])).toOption.isNone

/-- The run's parameters on the salt session of `counting 0`. -/
private def toy : V Params := do pure ⟨(← session PouwWindow.SALT 0 (counting 0)).commitment, 0, 3⟩

#guard (do
    let pp ← toy
    let j := Json.mkObj [("coins", pp.coins.toJson), ("epoch", (1 : Nat)), ("samples", (3 : Nat))]
    pure ((← decodeParams j).samples, (← decodeParams j).coins.root == pp.coins.root)).toOption == some (3, true)

/-- What the verifier holds once the prover sent the run's commitment `run`. -/
private def heldWith (run : String) : Held := #[some ⟨run.toUTF8, 0⟩]

private def runRootOf (run : String) : V ByteArray := do runRoot (← toy) (heldWith run)

private def window : String :=
  "{\"dropped\":[],\"record\":{\"format\":\"verity/registration/v2\",\"registered\":[]},\"rounds\":null}"

-- passes that do not load leave no root for the sample's coin to open after: the verifier refuses before it opens it
#guard match runRootOf "{}" with
  | .error why => why == s!"{NO_SAMPLE}: keys are not manifests, record, window"
  | .ok _ => false
#guard match runRootOf ("{\"manifests\":[{}],\"record\":\"" ++ String.ofList (List.replicate 128 '0') ++
    "\",\"window\":" ++ window ++ "}") with
  | .error why => why.startsWith s!"{NO_SAMPLE}: "
  | .ok _ => false

/-- A plan that opens tile 5 of pass 0 and tile 7 of pass 1, of no passes. -/
private def planned : Plan :=
  { passes := [], root := .empty, source := .empty, todo := [(0, 5), (1, 7)], drawn := 1, picks := [(0, 5)] }

private def claimRefusal (claims : String) : Option String :=
  match claimsOf planned claims.toUTF8 with
  | .error why => some why
  | .ok _ => none

-- the claim names tiles the sample opens, each [pass, tile], in canonical JSON
#guard (claimsOf planned "{\"over\":[[1,7]]}".toUTF8).toOption == some [(1, 7)]
#guard claimRefusal "{\"over\":[]}" == none
#guard claimRefusal "{\"over\": []}" == some CLAIMED
#guard claimRefusal "{\"over\":[[1]]}" == some CLAIMED
#guard claimRefusal "{\"under\":[]}" == some CLAIMED
#guard claimRefusal "{\"over\":[[1,5]]}" == some (UNOPENED 1 5)
-- a tile no pass numbers has no matrix multiplication's run, and the plan's own position is none
private def unrun : Protocol.Commitment :=
  { manifests := [], record := .empty, window := .null, windowDigest := .empty, rounds := none, dropped := [],
    bytes := .empty }

#guard (members unrun planned []).isEmpty
#guard (placed planned).all (·.2.2.isNone)

/-- What the verifier holds at the last round where the run of `over(matmul)` ended with `bit`. -/
private def heldAt (bit : ByteArray) : Held := (Array.replicate MATMULS none).push (some ⟨bit, 0⟩)

private def lastRefusal (bit : ByteArray) : Option String :=
  match check { coins := .live ⟨"", 0, [], .empty⟩, draws := 1, record := { commitment := .empty, source := .empty } } planned [] .null (heldAt bit) with
  | .error why => some why
  | .ok _ => none

#guard lastRefusal Core.REJECT == some MATMULS_REJECTED
#guard lastRefusal Core.ACCEPT == some (refused (UNPLACED 0 5))

end PouwVerifier.PearlPlus.RunSpec
