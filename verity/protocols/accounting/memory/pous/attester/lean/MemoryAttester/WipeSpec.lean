/-
The streamed wipe's run as a spec: the session id the verifier derives, the memory attester's coins, its fill in chunks,
the prover's ack, its commitment to its coins, the timed reads message by message, the signed record, the prover's
relayed evidence, the attester's openings, and the verifier's last round, the wipe's check (`WipeProtocol`).
-/
module

public import MemoryAttester.WipeProtocol
public import MemoryAttester.Session
meta import MemoryAttester.WipeProtocol
meta import MemoryAttester.Session

@[expose] public section

namespace MemoryAttester.WipeSpec

open Lean (Json)
open Flock
open Core (Party Held Message Order Spec Hosted)
open StreamedWipe (LABEL_BYTES COMPLETE)
open Flock.SessionCoins (LATE)

/-- The memory attester. -/
def ATTESTER : Party := .attester "memory"

/-! The device's functions the spec names. The prover's: `ACK` keeps the fill it is handed, every chunk's labels in
order, and gives one byte;
`LABEL` gives the kept label the 8-byte index it is handed names. The attester's: `SIGN` is handed the session id,
what it is derived from and the record's digest (`MemoryAttester.signing`), and gives its signature of the id and the
digest, as `{"public_key", "scheme", "signature"}`, once its session log takes the id. -/

def ACK : String := "ack"

def LABEL : String := "label"

def SIGN : String := "sign"

def KEY_DOMAIN : String := "verity/pous/streamed-wipe-labels/v1"

def COIN_DOMAIN : String := "verity/pous/streamed-wipe-coins/v1"

def LABEL_TAG : ByteArray := "verity-pous/streamed-wipe/label/v1".toUTF8.push 0

/-- `streamed_wipe.wipe_key`: the labels' key for one server and one session, from the attester's secret. -/
def key (secret server session : ByteArray) : ByteArray :=
  FlockSoundness.Randomness.derive secret KEY_DOMAIN [("server", .bytes server), ("session", .bytes session)]

/-- `streamed_wipe.label`: `SHA-512(LABEL_TAG ‖ K ‖ u64 i)`. -/
def label (key : ByteArray) (i : Nat) : ByteArray := Sha512.hash (LABEL_TAG ++ key ++ be64 i.toUInt64)

/-- `streamed_wipe.labels key 0 n`: the fill, `L_0 ‖ … ‖ L_{n-1}`. -/
def fill (key : ByteArray) (n : Nat) : ByteArray := (List.range n).foldl (fun out i => out ++ label key i) .empty

/-- Coin `j` of `streamed_wipe.sample_indices(coin, server, session, n, k)`, uniform in `[0, n)`. -/
def coinIndex (secret server session : ByteArray) (n j : Nat) : V Nat := do
  if secret.isEmpty || n == 0 then throw "a wipe's coins take a nonempty secret and at least one label"
  let k := FlockSoundness.Randomness.derive secret COIN_DOMAIN
    [("server", .bytes server), ("session", .bytes session), ("n", .int n)]
  match FlockSoundness.Randomness.uniform k n [.int j] DRAW_BYTES with
  | some i => pure i
  | none => throw s!"coin {j}'s stream ran out at {DRAW_BYTES} bytes"

/-- The most labels one message of the fill carries: 1 MiB of labels. -/
def CHUNK_MAX : Nat := 2 ^ 20 / LABEL_BYTES

def CHUNK_REFUSED : String := s!"a fill chunk is 1 to {CHUNK_MAX} labels"

/-- The verifier's own parameters: the server it wipes, the wipe's labels, reads, deadline and tiers (one index a
batch, the reveal the guarantee covers), the fill floor in bytes the card file gives for the server's card
(`store.wipe_fill`), the labels each message of the fill carries (at most `CHUNK_MAX`), the memory attesters' keys it
accepts a signature under, and the audit's binding, the auditor's, which the session id is derived from
(`sessionIdOf`). -/
structure Params where
  server : ByteArray
  wipe : StreamedWipe.Params
  fill : Nat
  chunk : Nat
  trusted : Array ByteArray
  audit : ByteArray

def hexJ (b : ByteArray) : Json := .str (hexOf b)

def Params.toJson (p : Params) : Json :=
  Json.mkObj [("audit", hexJ p.audit), ("chunk", Lean.toJson p.chunk), ("fill", Lean.toJson p.fill),
    ("k", Lean.toJson p.wipe.k), ("labels", Lean.toJson p.wipe.labels),
    ("limit_ns", Lean.toJson p.wipe.limitNs), ("server", hexJ p.server),
    ("tiers", .arr (p.wipe.tiers.map fun (t, b) => .arr #[.str t, Lean.toJson b])), ("trusted", .arr (p.trusted.map hexJ))]

/-- Parameters whose labels fill less than their fill floor are refused by the command's own name (`underFilled`), and
a chunk of no labels or more than `CHUNK_MAX` by `CHUNK_REFUSED`. -/
def decodeParams : Json → V Params :=
  exactly (fun j => do
    let tiers ← (← J.arr j "tiers" "params").mapM fun t => do
      let a ← J.asArr t "params.tiers"
      if a.size != 2 then throw "params.tiers: a tier is [name, bytes]"
      pure (← J.asStr a[0]! "params.tiers", ← J.asNat a[1]! "params.tiers")
    let wipe : StreamedWipe.Params := { labels := ← J.nat j "labels" "params", k := ← J.nat j "k" "params", batch := 1,
                                        limitNs := ← J.nat j "limit_ns" "params", tiers }
    if let .error e := wipe.check then throw s!"params: {e}"
    let server ← hexField j "server" "params"
    if server.isEmpty then throw "params: a server id is nonempty"
    let fill ← J.nat j "fill" "params"
    if wipe.labels * LABEL_BYTES < fill then
      throw s!"params: {WipeProtocol.underFilled (wipe.labels * LABEL_BYTES) fill}"
    let chunk ← J.nat j "chunk" "params"
    if chunk == 0 || chunk > CHUNK_MAX then throw s!"params: {CHUNK_REFUSED}"
    pure ⟨server, wipe, fill, chunk, ← hexArr j "trusted" "params", ← hexField j "audit" "params"⟩)
    Params.toJson

/-! The places of the order's rounds. -/

def SESSION_AT : Nat := 0

def SECRET_AT : Nat := 1

/-- The place of the fill's first chunk; the others follow it. -/
def FILL_AT : Nat := 2

/-- The messages the fill takes, `chunk` labels each but the last. -/
def chunks (pp : Params) : Nat := (pp.wipe.labels + pp.chunk - 1) / pp.chunk

/-- The place of the prover's ack, after the fill's last chunk. The attester's coins are at the next place and its
commitment to them after that. -/
def ackAt (pp : Params) : Nat := FILL_AT + chunks pp

def coinsAt (pp : Params) : Nat := ackAt pp + 1

def commitAt (pp : Params) : Nat := ackAt pp + 2

/-- The place of read `j`'s index. Its answer is at the next place. -/
def readAt (pp : Params) (j : Nat) : Nat := ackAt pp + 3 + 2 * j

/-- The place of the attester's record. Its signature is at the next place, the evidence after it, and the attester's
openings of its coins after that. -/
def recordAt (pp : Params) : Nat := readAt pp pp.wipe.k

def SESSION_ID : Nat := 32

def SECRET : Nat := 32

def INDEX : Nat := 8

/-- The commitment the wipe's check reads, from the verifier's parameters and its session id. -/
def commitment (pp : Params) (session : ByteArray) : StreamedWipe.Commitment := ⟨pp.server, session, pp.wipe⟩

def text (j : Json) : V ByteArray := do pure (← Flock.canon j).toUTF8

/-- What the session id is on: the digest of the wipe's commitment at no session, its server and parameters. -/
def binding (pp : Params) : V ByteArray := do pure (Sha512.hash (← text (commitment pp .empty).toJson))

/-- The salt the session id is under: zeros, since a wipe has no setup whose salt the attester drew. -/
def ID_SALT : ByteArray := ⟨Array.replicate ID_SALT_BYTES 0⟩

/-- The session id: the audit's on `binding` under `ID_SALT` (`MemoryAttester.sessionId`). -/
def sessionIdOf (pp : Params) : V ByteArray := do sessionId pp.audit (← binding pp) ID_SALT

/-- The labels' key, from the secret the attester flips. -/
def attesterKey (pp : Params) (held : Held) : ByteArray :=
  key ((held.bytes SECRET_AT).extract 0 SECRET) pp.server (held.bytes SESSION_AT)

/-- The attester's coins (`MemoryAttester.Coins`), from the fresh bytes it flips. -/
def coinsOf (pp : Params) (held : Held) : Coins := Coins.of pp.wipe.k (held.bytes (coinsAt pp))

/-- The label read `j` names. -/
def index (pp : Params) (j : Nat) (held : Held) : V Nat :=
  coinIndex (coinsOf pp held).source pp.server (held.bytes SESSION_AT) pp.wipe.labels j

/-- The attester's coin tree over the labels its reads name, and its commitment to it. -/
def coined (pp : Params) (held : Held) : V (CoinTree × CoinCommitment) := do
  (coinsOf pp held).commit (held.bytes SESSION_AT) pp.wipe.labels (← (Array.range pp.wipe.k).mapM (index pp · held))

def wrong (j : Nat) : String := s!"wipe: read {j}'s answer is not its label"

/-- The attester's check of read `j`'s answer against its own label: a wrong answer is its abort. -/
def answered (pp : Params) (j : Nat) (held : Held) : V Unit := do
  if held.bytes (readAt pp j + 1) != label (attesterKey pp held) (← index pp j held) then throw (wrong j)

/-- The party's timestamp of entry `i`. -/
def stamp (held : Held) (i : Nat) : Nat := (held[i]?.join.map (·.time)).getD 0

/-- The first of the first `n` reads whose answer reached the attester more than `limitNs` after it sent the index,
on its own clock. -/
def lateRead (pp : Params) (held : Held) (n : Nat) : Option Nat :=
  (List.range n).find? fun j => stamp held (readAt pp j + 1) - stamp held (readAt pp j) > pp.wipe.limitNs

/-- The reads the attester challenged: every one, or those through the first late one. -/
def revealed (pp : Params) (held : Held) : Nat := ((lateRead pp held pp.wipe.k).map (· + 1)).getD pp.wipe.k

/-- How the session ended: late at a late read, complete otherwise. -/
def ended (pp : Params) (held : Held) : String := if (lateRead pp held pp.wipe.k).isSome then LATE else COMPLETE

/-- The attester's openings of the coins of the reads it challenged, at the labels it sent. -/
def openings (pp : Params) (held : Held) : V (Array CoinOpening) := do
  let (tree, _) ← coined pp held
  pure ((Array.range (revealed pp held)).map fun j => tree.openingAt j (indexOf (held.bytes (readAt pp j))))

/-- The challenged reads' batch records, from the attester's own timestamps: when it sent each index and when it
received each answer, and whether the answer is wrong. A wrong answer in time never reaches the record (`answered`);
a late one's batch counts it. -/
def batches (pp : Params) (held : Held) : V (Array StreamedWipe.Batch) :=
  (Array.range (revealed pp held)).mapM fun j => do
    let i ← index pp j held
    let answer := held.bytes (readAt pp j + 1)
    let wrong : Int := if answer == label (attesterKey pp held) i then 0 else 1
    pure ⟨j, j, 1, stamp held (readAt pp j), stamp held (readAt pp j + 1), wrong, Sha512.hash (be64 i.toUInt64 ++ answer)⟩

/-- When the attester sent the fill's first chunk and its last, on its own clock. -/
def fillNs (pp : Params) (held : Held) : Int × Int := (stamp held FILL_AT, stamp held (ackAt pp - 1))

/-- The attester's record of the session: how it ended, its salt, the fill's time on its clock (`fillNs`) and each
challenged read. It holds no start mark, since no network attester takes part. -/
def record (pp : Params) (held : Held) : V ByteArray := do
  if (lateRead pp held pp.wipe.k).isNone then answered pp (pp.wipe.k - 1) held
  let (t₀, t₁) := fillNs pp held
  text (Json.mkObj [("batches", .arr ((← batches pp held).map StreamedWipe.Batch.toJson)),
    ("ended", .str (ended pp held)), ("fill_end_ns", Lean.toJson t₁), ("fill_start_ns", Lean.toJson t₀),
    ("salt", hexJ ((held.bytes SECRET_AT).extract SECRET (SECRET + RECORD_SALT_BYTES))), ("start_mark", .str "")])

/-- What the attester's device is handed to sign (`signing`): the session id, what it is derived from, and the
record's digest (`StreamedWipe.message`). -/
def signed (pp : Params) (held : Held) : V ByteArray := do
  let session := held.bytes SESSION_AT
  let (t₀, t₁) := fillNs pp held
  let salt := (held.bytes SECRET_AT).extract SECRET (SECRET + RECORD_SALT_BYTES)
  pure (signing session pp.audit (← binding pp) ID_SALT
    (← StreamedWipe.message (commitment pp session) salt (ended pp held) .empty t₀ t₁ (← batches pp held)))

def intField (j : Json) (k ctx : String) : V Int := do J.asInt (← J.get j k ctx) s!"{ctx}.{k}"

/-- The evidence as the prover relays it, from the attester's record and signature it holds: the signed session, and
no egress count. -/
def relayed (pp : Params) (held : Held) : V ByteArray := do
  let r ← Core.canonicalJson (held.bytes (recordAt pp))
  let s ← Core.canonicalJson (held.bytes (recordAt pp + 1))
  let session : StreamedWipe.Signed := {
    commitment := commitment pp (held.bytes SESSION_AT), salt := ← hexField r "salt" "record"
    ended := ← J.str r "ended" "record", startMark := ← hexField r "start_mark" "record"
    fillStartNs := ← intField r "fill_start_ns" "record", fillEndNs := ← intField r "fill_end_ns" "record"
    batches := ← objs r "batches" "record" StreamedWipe.Batch.ofJson, scheme := ← J.str s "scheme" "signature"
    publicKey := ← hexField s "public_key" "signature", signature := ← hexField s "signature" "signature" }
  text (WipeProtocol.Evidence.toJson ⟨some session, none⟩)

/-- The run's case as the check reads it, from what the verifier holds: the check's params at its session id, the
commitment its parameters and session id make, and the evidence the prover relayed. -/
def case (pp : Params) (held : Held) : V (ByteArray × ByteArray × ByteArray) := do
  let session := held.bytes SESSION_AT
  pure (← text (WipeProtocol.Params.toJson ⟨pp.server, session, pp.trusted⟩), ← text (commitment pp session).toJson,
    held.bytes (recordAt pp + 2))

/-- The evidence's session, refused by name (`MemoryAttester.late`, at its last read) where the attester signed it as
ended late. -/
def onTime (evidence : ByteArray) : V Unit := do
  let some s := (← WipeProtocol.decodeEvidence evidence).signed | pure ()
  if s.ended == LATE then
    match s.batches.back? with
    | some r => throw (MemoryAttester.late r.first.toNat r.sendNs r.receiptNs)
    | none => throw MemoryAttester.LATE_REFUSED

/-- `P`'s check accepts the run's `case` and publishes the statement `x`. -/
def accepts (P : Core.Protocol) (pp : Params) (x : Json) (held : Held) : V Unit := do
  let (params, committed, evidence) ← case pp held
  Core.Protocol.accepted (P.answer params committed evidence) x

/-- The attester's openings, which it sent the verifier after the evidence, open under the commitment it sent the
verifier before its first read, one for each read the evidence's session records, and are of this session's reads;
`UNOPENED` otherwise. -/
def coinsOpened (pp : Params) (held : Held) : V Unit := do
  let c ← CoinCommitment.ofJson (← Core.canonicalJson (held.bytes (commitAt pp)))
  let os ← openingsOf (← Core.canonicalJson (held.bytes (recordAt pp + 3)))
  let reads := ((← WipeProtocol.decodeEvidence (held.bytes (recordAt pp + 2))).signed.map (·.batches.size)).getD 0
  if c.session != held.bytes SESSION_AT || c.blocks != pp.wipe.labels || c.k != pp.wipe.k || os.size != reads then
    throw UNOPENED
  opened c os

/-- **The last round.** The evidence's session is on time (`onTime`), its reads open under the attester's commitment
(`coinsOpened`), and `accepts`. -/
def check (P : Core.Protocol) (pp : Params) (x : Json) (held : Held) : V Unit := do
  onTime (held.bytes (recordAt pp + 2))
  coinsOpened pp held
  accepts P pp x held

/-- A message of the attester's to the prover that Lean computes whole. -/
def fromAttester (size : Nat) (compute : Held → V ByteArray) (exact : Bool := true) : Message Unit :=
  { sender := ATTESTER, receivers := [.prover], size, exact, compute := fun view => compute view.held }

/-- What the attester sends at read `j`: nothing once an earlier read was late, so that no challenge follows a late
answer; otherwise, the answer before checked where it came in time, the label it names. -/
def challenge (pp : Params) (j : Nat) (held : Held) : V ByteArray := do
  if (lateRead pp held j).isSome then return .empty
  if j > 0 then answered pp (j - 1) held
  pure (be64 (← index pp j held).toUInt64)

/-- The labels of the fill's chunk `i`: labels `chunk·i` up to the next chunk's first, or the last label. -/
def chunkOf (pp : Params) (i : Nat) : List Nat :=
  (List.range pp.chunk).filterMap fun l => if pp.chunk * i + l < pp.wipe.labels then some (pp.chunk * i + l) else none

/-- The labels of `key` that `chunkOf` names, in order. -/
def chunkBytes (pp : Params) (key : ByteArray) (i : Nat) : ByteArray :=
  (chunkOf pp i).foldl (fun out l => out ++ label key l) .empty

/-- The fill's chunk `i`: the attester sends the prover the labels `chunkOf` names, of the key its secret gives. -/
def fillChunk (pp : Params) (i : Nat) (next : Order Unit) : Order Unit :=
  .round (fromAttester ((chunkOf pp i).length * LABEL_BYTES) fun held =>
    pure (chunkBytes pp (attesterKey pp held) i)) fun _ =>
  next

/-- The fill the prover holds: its chunks in order. -/
def filled (pp : Params) (held : Held) : ByteArray :=
  (List.range (chunks pp)).foldl (fun out i => out ++ held.bytes (FILL_AT + i)) .empty

/-- Read `j`: the attester names a label, or nothing (`challenge`), and the prover's device answers with it, or
nothing. The attester times the answer on its own clock (`lateRead`); no deadline aborts the run. -/
def read (pp : Params) (j : Nat) (next : Order Unit) : Order Unit :=
  .round (fromAttester INDEX (challenge pp j) (exact := false)) fun _ =>
  .round { sender := .prover, receivers := [ATTESTER], size := LABEL_BYTES, exact := false,
           program := some LABEL, compute := fun view => pure (view.held.bytes (view.held.size - 1)) } fun _ =>
  next

/-- **The wipe's order.** The verifier derives the session id (`sessionIdOf`) and sends it to the attester and the
prover. The attester flips its secret and its record's salt, which it sends no one, and sends the fill, every label of
the key its secret gives, in `chunks` messages (`fillChunk`). The prover's device keeps it and acks after the last. The
attester flips its coins, which it sends no one, and sends the verifier its commitment to them (`coined`); in each of
the `k` reads it names a label and the prover answers with it; the attester times each answer against `limitNs` and
challenges nothing after a late one (`challenge`). The attester sends its record, late or complete, and then its
signature of it, the prover sends the verifier the evidence, the attester sends the verifier its openings of the reads
it challenged (`openings`), and the verifier's bit is `check`. -/
def order (P : Core.Protocol) (pp : Params) (x : Json) : Order Unit :=
  .round { sender := .verifier, receivers := [ATTESTER, .prover], size := SESSION_ID
           compute := fun _ => sessionIdOf pp } fun _ =>
  .round (.random ATTESTER [] (SECRET + RECORD_SALT_BYTES)) fun _ =>
  (List.range (chunks pp)).foldr (fillChunk pp) <|
  .round { sender := .prover, receivers := [ATTESTER], size := 1, program := some ACK,
           compute := fun view => pure (filled pp view.held) } fun _ =>
  .round (.random ATTESTER [] (coinBytes pp.wipe.k)) fun _ =>
  .round { sender := ATTESTER, receivers := [.verifier], size := Core.Protocol.MOST, exact := false,
           compute := fun view => do text (← coined pp view.held).2.toJson } fun _ =>
  (List.range pp.wipe.k).foldr (read pp) <|
  .round (fromAttester Core.Protocol.MOST (record pp) (exact := false)) fun _ =>
  .round { fromAttester Core.Protocol.MOST (signed pp) (exact := false) with program := some SIGN } fun _ =>
  .round { sender := .prover, receivers := [.verifier], size := Core.Protocol.MOST, exact := false,
           compute := fun view => relayed pp view.held } fun _ =>
  .round { sender := ATTESTER, receivers := [.verifier], size := Core.Protocol.MOST, exact := false,
           compute := fun view => do text (openingsJson (← openings pp view.held)) } fun _ =>
  .last fun view => check P pp x view.held

/-- **The wipe's run as a spec**, under `P`'s id: the statement is what `P`'s check publishes
(`Core.Protocol.outputs`), and the prover is given nothing. -/
def spec (P : Core.Protocol) : Spec where
  id := P.id
  Params := Params
  Statement := Json
  Input := Unit
  parties := [.prover, ATTESTER, .verifier]
  order := order P

def hosted (P : Core.Protocol) : Hosted where
  spec := spec P
  params := decodeParams
  statement j := pure j
  input _ := pure ()

/-! `label` is `streamed_wipe.label` on fixed keys, the coins are in range, the attester refuses a wrong answer by
name, and parameters under their fill floor or with a chunk out of bounds are refused by name. -/

private def bytesOf (n : Nat) (b : UInt8) : ByteArray := ⟨Array.replicate n b⟩

#guard hexOf (label (bytesOf 32 0) 0) ==
  "fe4effb4af50364b0835dd4dd9d933aa29157e07526281087369f44f4aa4448ce4a9f8efd9affdda13f0e18851f4ea4054794d2e82a6e9520e890f466f2ac3b9"
#guard hexOf (label ⟨(Array.range 32).map (·.toUInt8)⟩ 5) ==
  "6377676f7ab395253c8fc70a0a927dd2fc79a0fff8a57bb820cd230a39760dac4cdf3a25fb8b2e47d5c441c4db80a1c69c9c17011f42528a4ec98881d68ba202"
#guard hexOf (key (bytesOf 32 6) "n0".toUTF8 (bytesOf 32 5)) ==
  "5fb37d7a913ea1c73b8de1468d7fd34e841bb78da99d1c4d0bfb7ee2d5aeec01"
#guard ((List.range 3).mapM fun j => coinIndex (bytesOf 32 7) "n0".toUTF8 (bytesOf 32 5) 4 j).toOption == some [3, 1, 1]

private def TOY : Params :=
  ⟨"n0".toUTF8, ⟨4, 3, 1, 1000, #[("gpu", 4 * LABEL_BYTES)]⟩, 4 * LABEL_BYTES, 3, #[], ⟨Array.replicate 64 2⟩⟩

/-! The fill's chunks cover its labels once, in order, and the prover's device is handed the whole fill. -/

#guard chunks TOY == 2 && (List.range (chunks TOY)).flatMap (chunkOf TOY) == List.range 4
#guard chunks { TOY with chunk := 4 } == 1 && chunks { TOY with chunk := 1 } == 4
#guard filled TOY #[none, none, some ⟨bytesOf (3 * LABEL_BYTES) 1, 0⟩, some ⟨bytesOf LABEL_BYTES 2, 0⟩] ==
  bytesOf (3 * LABEL_BYTES) 1 ++ bytesOf LABEL_BYTES 2
#guard (List.range (chunks TOY)).foldl (fun out i => out ++ chunkBytes TOY (bytesOf 32 6) i) .empty ==
  fill (bytesOf 32 6) 4

private def attesterHeld (answers : List ByteArray) : Held :=
  #[some ⟨bytesOf SESSION_ID 5, 0⟩, some ⟨bytesOf (SECRET + RECORD_SALT_BYTES) 6, 0⟩, none, none, none,
    some ⟨bytesOf (coinBytes 3) 7, 0⟩, none] ++ (answers.flatMap fun a => [some ⟨bytesOf INDEX 0, 0⟩, some ⟨a, 0⟩]).toArray

private def labelOf (j : Nat) : ByteArray :=
  match index TOY j (attesterHeld []) with
  | .ok i => label (attesterKey TOY (attesterHeld [])) i
  | .error _ => .empty

#guard (List.range TOY.wipe.k).all fun j => (index TOY j (attesterHeld [])).toOption.all (· < TOY.wipe.labels)
#guard (record TOY (attesterHeld ((List.range 3).map labelOf))).isOk
#guard (answered TOY 1 (attesterHeld [labelOf 0, bytesOf LABEL_BYTES 0])).toOption.isNone
#guard match record TOY (attesterHeld [labelOf 0, labelOf 1, bytesOf LABEL_BYTES 0]) with
  | .error reason => reason == wrong 2
  | .ok _ => false
/-! A read answered past the limit on the attester's clock is the last challenge: the record ends late after it, its
batch counting a wrong answer, and the verifier refuses evidence signed so by name. -/

/-- What the attester holds once reads were sent and answered, each answer with the times it was sent and answered. -/
private def timedHeld (answers : List (ByteArray × Nat × Nat)) : Held :=
  #[some ⟨bytesOf SESSION_ID 5, 0⟩, some ⟨bytesOf (SECRET + RECORD_SALT_BYTES) 6, 0⟩, none, none, none,
    some ⟨bytesOf (coinBytes 3) 7, 0⟩, none] ++ (answers.flatMap fun (a, s, r) => [some ⟨bytesOf INDEX 0, s⟩, some ⟨a, r⟩]).toArray

private def LATE_HELD : Held :=
  timedHeld [(labelOf 0, 0, 1000), (bytesOf LABEL_BYTES 0, 1000, 2001), (.empty, 2001, 2002)]

#guard ended TOY LATE_HELD == LATE && revealed TOY LATE_HELD == 2
#guard (record TOY LATE_HELD).isOk
#guard ((batches TOY LATE_HELD).toOption.map fun b => b.map (·.wrong)) == some #[0, 1]
#guard (challenge TOY 2 (timedHeld [(labelOf 0, 0, 1000), (labelOf 1, 1000, 2001)])).toOption == some .empty

private def evidenceOf (ended : String) : ByteArray :=
  (text (WipeProtocol.Evidence.toJson ⟨some {
    commitment := commitment TOY (bytesOf SESSION_ID 5), salt := bytesOf 64 6, ended := ended, startMark := .empty,
    fillStartNs := 0, fillEndNs := 0,
    batches := #[⟨0, 0, 1, 0, 1000, 0, bytesOf 64 0⟩, ⟨1, 1, 1, 1000, 2001, 1, bytesOf 64 0⟩], scheme := "s",
    publicKey := bytesOf 2 1, signature := bytesOf 2 2 }, none⟩)).toOption.getD .empty

#guard match onTime (evidenceOf LATE) with
  | .error reason => reason == MemoryAttester.late 1 1000 2001
  | .ok _ => false
#guard (onTime (evidenceOf COMPLETE)).isOk

#guard (decodeParams TOY.toJson).isOk
#guard match decodeParams { TOY with fill := 4 * LABEL_BYTES + 1 }.toJson with
  | .error reason => reason == s!"params: {WipeProtocol.underFilled (4 * LABEL_BYTES) (4 * LABEL_BYTES + 1)}"
  | .ok _ => false
#guard [0, CHUNK_MAX + 1].all fun c => match decodeParams { TOY with chunk := c }.toJson with
  | .error reason => reason == s!"params: {CHUNK_REFUSED}"
  | .ok _ => false

end MemoryAttester.WipeSpec
