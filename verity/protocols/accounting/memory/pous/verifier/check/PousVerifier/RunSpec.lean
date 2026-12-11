/-
PoUS's run as a spec, on a store set up before it: the memory attester's challenge phase message by message, and the
verifier's last round, the run's check (`RunProtocol`) at the session id the verifier derives.
-/
module

public import PousVerifier.RunProtocol
public import MemoryAttester.Session
meta import PousVerifier.RunProtocol
meta import MemoryAttester.Session

@[expose] public section

namespace PousVerifier.RunSpec

open Lean (Json)
open Flock MemoryAttester
open Flock.SessionCoins (COMPLETE LATE)
open Core (Party Held Message Order Spec Hosted)

/-- The memory attester. -/
def ATTESTER : Party := .attester "memory"

/-! The device's functions the spec names. The prover's: `BLOCK` gives the block of `C*` the index it is handed names;
`EVIDENCE` gives the run's evidence, the setup's among it, around the session it is handed. The attester's: `SIGN`
is handed the session id, what it is derived from and the record's digest (`MemoryAttester.signing`), and gives its
signature of the id and the digest, as `{"public_key", "scheme", "signature"}`, once its session log takes the id. -/

def BLOCK : String := "block"

def EVIDENCE : String := "evidence"

def SIGN : String := "sign"

structure Params where
  point : Run.Point
  /-- What the setup of the store published, before the run: the run's commitment. -/
  setup : SetupProtocol.Public
  /-- The memory attesters' keys the verifier accepts a signature under. -/
  trusted : Array ByteArray
  /-- Exchanges before the first timed one, each for block 0 and with no deadline. -/
  warmups : Nat
  /-- The audit's binding, the auditor's: the session id is derived from it and the setup (`sessionIdOf`). -/
  audit : ByteArray

def Params.toJson (p : Params) : Json :=
  Json.mkObj [("audit", .str (Flock.hexOf p.audit)), ("point", RunProtocol.pointJson p.point), ("setup", p.setup.toJson),
    ("trusted", .arr (p.trusted.map fun b => .str (Flock.hexOf b))), ("warmups", p.warmups)]

def decodeParams : Json → V Params :=
  exactly (fun j => do
    pure ⟨← Run.Point.ofJson (← J.get j "point" "params"), ← SetupProtocol.Public.ofJson (← J.get j "setup" "params"),
      ← hexArr j "trusted" "params", ← J.nat j "warmups" "params", ← hexField j "audit" "params"⟩)
    Params.toJson

/-! The places of the order's first rounds. -/

def SESSION_AT : Nat := 0

def COINS_AT : Nat := 1

def OPEN_AT : Nat := 2

/-- The place of exchange `i`'s index, the warm-ups first. Its answer is at the next place. -/
def exchangeAt (i : Nat) : Nat := 3 + 2 * i

/-- The place of the attester's record. Its signature is at the next place, and the evidence after it. -/
def recordAt (pp : Params) : Nat := exchangeAt (pp.warmups + pp.point.k)

def SESSION_ID : Nat := 32

def INDEX : Nat := 8

/-- The fresh bytes the attester flips for a session of `k` rounds: its coins (`MemoryAttester.Coins`) and its record's
salt. -/
def flipBytes (k : Nat) : Nat := coinBytes k + RECORD_SALT_BYTES

def sessionOf (held : Held) : ByteArray := held.bytes SESSION_AT

/-- The session id: the audit's on the setup's commitment under the setup's salt (`MemoryAttester.sessionId`). -/
def sessionIdOf (pp : Params) : V ByteArray := sessionId pp.audit pp.setup.commitment pp.setup.salt

/-- The record's salt the attester flips after its coins. -/
def recordSaltOf (k : Nat) (bytes : ByteArray) : ByteArray := bytes.extract (coinBytes k) (flipBytes k)

/-- The challenge phase as the attester holds it after its coins. -/
structure Phase where
  /-- What it opens the phase with. -/
  commitment : ChallengePhaseCommitment
  tree : CoinTree
  recordSalt : ByteArray

/-- The attester's challenge phase: the session id is the verifier's, the root the setup's, the coins its own. -/
def phase (pp : Params) (held : Held) : V Phase := do
  let session := sessionOf held
  let coins := Coins.of pp.point.k (held.bytes COINS_AT)
  let q := pp.point.params
  let (tree, c) ← coins.commit session q.blocks (← sampleIndices coins.source session q.blocks pp.point.k)
  pure {
    commitment := ⟨session, c.root, c.key, q.blocks, pp.point.k, pp.point.limitNs, q.blockBytes, pp.setup.root⟩
    tree, recordSalt := recordSaltOf pp.point.k (held.bytes COINS_AT) }

/-- The attester's coins, which it sends no one: its fresh bytes, and after them the index of each timed round, which
it derives from them once. -/
def coins (pp : Params) : Message Unit :=
  { sender := ATTESTER, receivers := [], size := flipBytes pp.point.k + pp.point.k * INDEX
    randomness := flipBytes pp.point.k
    compute := fun view => do
      let coins := Coins.of pp.point.k view.randomness
      let indices ← sampleIndices coins.source (sessionOf view.held) pp.point.params.blocks pp.point.k
      pure (indices.foldl (fun bytes i => bytes ++ Flock.be64 i.toUInt64) view.randomness) }

/-- The block the attester names in timed round `j`, as it sends it. -/
def index (pp : Params) (j : Nat) (held : Held) : ByteArray :=
  let first := flipBytes pp.point.k + j * INDEX
  (held.bytes COINS_AT).extract first (first + INDEX)

/-- The party's timestamp of entry `i`. -/
def stamp (held : Held) (i : Nat) : Nat := (held[i]?.join.map (·.time)).getD 0

/-- The first of the first `n` timed rounds whose block reached the attester more than `limitNs` after it sent the
index, on its own clock. -/
def lateRound (pp : Params) (held : Held) (n : Nat) : Option Nat :=
  (List.range n).find? fun j =>
    let place := exchangeAt (pp.warmups + j)
    stamp held (place + 1) - stamp held place > pp.point.limitNs

/-- The timed rounds the attester challenged: every one, or those through the first late one. -/
def revealed (pp : Params) (held : Held) : Nat := ((lateRound pp held pp.point.k).map (· + 1)).getD pp.point.k

/-- How the phase ended: late at a late round, complete otherwise. -/
def ended (pp : Params) (held : Held) : String := if (lateRound pp held pp.point.k).isSome then LATE else COMPLETE

/-- The challenged rounds' records, from the attester's own timestamps: when it sent each index and when it received
each block. -/
def rounds (pp : Params) (held : Held) : Array MemoryAttester.Round :=
  (Array.range (revealed pp held)).map fun j =>
    let place := exchangeAt (pp.warmups + j)
    ⟨j, indexOf (held.bytes place), stamp held place, stamp held (place + 1),
      MemoryAttester.blockDigest (held.bytes (place + 1))⟩

def text (j : Json) : V ByteArray := do pure (← Flock.canon j).toUTF8

/-- The attester's record of the phase: how it ended, its salt, each challenged round and its coin's opening. -/
def record (pp : Params) (held : Held) : V ByteArray := do
  let ph ← phase pp held
  text (Json.mkObj [("ended", .str (ended pp held)),
    ("openings", .arr ((Array.range (revealed pp held)).map fun j =>
      (ph.tree.openingAt j (indexOf (held.bytes (exchangeAt (pp.warmups + j))))).toJson)),
    ("rounds", .arr ((rounds pp held).map MemoryAttester.Round.toJson)), ("salt", .str (Flock.hexOf ph.recordSalt))])

/-- What the attester's device is handed to sign (`signing`): the session id, what it is derived from, and the
record's digest (`message`). -/
def signed (pp : Params) (held : Held) : V ByteArray := do
  let ph ← phase pp held
  pure (signing ph.commitment.session pp.audit pp.setup.commitment pp.setup.salt
    (← MemoryAttester.message ph.commitment ph.recordSalt (ended pp held) (rounds pp held)))

/-- The session as the prover relays it, from the three messages of the attester's it holds: the commitment, the
record and the signature, in the form the check reads (`Run.ChallengePhaseRecord`). -/
def relayed (pp : Params) (held : Held) : V ByteArray := do
  let c ← ChallengePhaseCommitment.ofJson (← Core.canonicalJson (held.bytes OPEN_AT))
  let r ← Core.canonicalJson (held.bytes (recordAt pp))
  let s ← Core.canonicalJson (held.bytes (recordAt pp + 1))
  let phase : SignedChallengePhase := {
    commitment := c, salt := ← hexField r "salt" "record", ended := ← J.str r "ended" "record"
    rounds := ← objs r "rounds" "record" MemoryAttester.Round.ofJson, scheme := ← J.str s "scheme" "signature"
    publicKey := ← hexField s "public_key" "signature", signature := ← hexField s "signature" "signature" }
  text (Run.ChallengePhaseRecord.toJson ⟨phase, c, ← objs r "openings" "record" CoinOpening.ofJson⟩)

/-- The run's case as the check reads it, from what the verifier holds: the check's params at the session the
verifier flipped, the setup's public outputs and the evidence the prover relayed. -/
def case (pp : Params) (held : Held) : V (ByteArray × ByteArray × ByteArray) := do
  pure (← text (RunProtocol.Params.toJson ⟨pp.point, sessionOf held, pp.trusted⟩), ← text pp.setup.toJson,
    held.bytes (recordAt pp + 2))

/-- The evidence's session, refused by name (`MemoryAttester.late`, at its last round) where the attester signed it as
ended late. -/
def onTime (evidence : ByteArray) : V Unit := do
  let (j, _) ← Core.Canonical.read evidence
  let s ← J.get (← J.get j "session" "evidence") "signed" "evidence.session"
  if (← J.str s "ended" "evidence.session.signed") == LATE then
    match (← objs s "rounds" "evidence.session.signed" MemoryAttester.Round.ofJson).back? with
    | some r => throw (MemoryAttester.late r.j r.sendNs r.receiptNs)
    | none => throw MemoryAttester.LATE_REFUSED

/-- `P`'s check (`RunProtocol.check` under `P`'s signature schemes) accepts the run's `case`, the setup among it,
which the evidence carries, and publishes the statement `x`. -/
def accepts (P : Core.Protocol) (pp : Params) (x : Json) (held : Held) : V Unit := do
  let (params, setup, evidence) ← case pp held
  Core.Protocol.accepted (P.answer params setup evidence) x

/-- **The last round.** The evidence's session is on time (`onTime`), and `accepts`. -/
def check (P : Core.Protocol) (pp : Params) (x : Json) (held : Held) : V Unit := do
  onTime (held.bytes (recordAt pp + 2))
  accepts P pp x held

/-- A message of the attester's to the prover that Lean computes whole. -/
def fromAttester (compute : Held → V ByteArray) : Message Unit :=
  { sender := ATTESTER, receivers := [.prover], size := Core.Protocol.MOST, exact := false,
    compute := fun view => compute view.held }

/-- One exchange: the attester names a block, or nothing, and the prover's device answers with it, or nothing. The
attester times the answer on its own clock (`lateRound`); no deadline aborts the run. -/
def exchange (pp : Params) (index : Held → ByteArray) (next : Order Unit) : Order Unit :=
  .round { sender := ATTESTER, receivers := [.prover], size := INDEX, exact := false
           compute := fun view => pure (index view.held) } fun _ =>
  .round { sender := .prover, receivers := [ATTESTER], size := pp.point.params.blockBytes, exact := false,
           program := some BLOCK, compute := fun view => pure (view.held.bytes (view.held.size - 1)) } fun _ =>
  next

def exchanges (pp : Params) (count : Nat) (index : Nat → Held → ByteArray) (next : Order Unit) : Order Unit :=
  (List.range count).foldr (fun i rest => exchange pp (index i) rest) next

/-- What the attester sends in timed round `j`: its index, or nothing once an earlier round was late, so that no
challenge follows a late answer. -/
def challenge (pp : Params) (j : Nat) (held : Held) : ByteArray :=
  if (lateRound pp held j).isSome then .empty else index pp j held

/-- **PoUS's order.** The verifier derives the session id (`sessionIdOf`) and sends it to the attester and the prover.
The attester flips its coins, which it sends no one, and opens the phase with its commitment to them and to the setup's
root. After the warm-ups, in each of the `k` timed rounds the attester names a block and the prover answers with it; the
attester times each answer against `limitNs` and challenges nothing after a late one (`challenge`). The attester sends
its record, late or complete, and then its signature of it, the prover sends the verifier the evidence, and the
verifier's bit is `check`. -/
def order (P : Core.Protocol) (pp : Params) (x : Json) : Order Unit :=
  .round { sender := .verifier, receivers := [ATTESTER, .prover], size := SESSION_ID
           compute := fun _ => sessionIdOf pp } fun _ =>
  .round (coins pp) fun _ =>
  .round (fromAttester fun held => do text (← phase pp held).commitment.toJson) fun _ =>
  exchanges pp pp.warmups (fun _ _ => Flock.be64 0) <|
  exchanges pp pp.point.k (challenge pp) <|
  .round (fromAttester (record pp)) fun _ =>
  .round { fromAttester (signed pp) with program := some SIGN } fun _ =>
  .round { sender := .prover, receivers := [.verifier], size := Core.Protocol.MOST, exact := false,
           program := some EVIDENCE, compute := fun view => relayed pp view.held } fun _ =>
  .last fun view => check P pp x view.held

/-- **PoUS's run as a spec**, under `P`'s id: the statement is what `P`'s check publishes (`Core.Protocol.outputs`),
and the prover is given nothing, since each of its messages is its device's function. -/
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

/-! The attester's coins give a key and salts the coin tree takes, and each coin it commits to opens under its
commitment as the verifier checks it. -/

private def bytesOf (n : Nat) (b : UInt8) : ByteArray := ⟨Array.replicate n b⟩

private def TOY : Params :=
  ⟨⟨⟨64, 3, 4, 1⟩, 3, 1000⟩, ⟨4, bytesOf 64 1, bytesOf Merkle.DIGEST 6, bytesOf Run.SALT 3⟩, #[], 1, bytesOf 64 2⟩

private def NAMED : Held := #[some ⟨bytesOf SESSION_ID 5, 0⟩]

/-- What the attester holds after it flips the fresh bytes `fresh`. -/
private def attesterHeld (fresh : ByteArray) : V Held := do
  pure (NAMED.push (some ⟨← (coins TOY).compute ⟨ByteArray.empty, NAMED, fresh, 0, none⟩, 0⟩))

/-- Each coin opens under the attester's commitment, and the index it names in each timed round is that coin's. -/
private def opens (fresh : ByteArray) : Bool :=
  match (do
    let held ← attesterHeld fresh
    pure (held, ← phase TOY held) : V (Held × Phase)) with
  | .ok (held, ph) => (List.range TOY.point.k).all fun j =>
      verifyCoin ph.commitment (ph.tree.opening j) && index TOY j held == Flock.be64 ph.tree.indices[j]!.toUInt64
  | .error _ => false

#guard opens (bytesOf (flipBytes TOY.point.k) 0xff)
#guard opens (bytesOf (flipBytes TOY.point.k) 0x01)

/-! A timed answer past the limit on the attester's clock is its round's last challenge: the record ends late after it,
and the verifier refuses evidence signed so by name. -/

/-- What the attester holds once timed rounds were sent and answered at `times`, in pairs. -/
private def timed (times : List Nat) : Held :=
  (List.replicate (exchangeAt TOY.warmups) (some ⟨.empty, 0⟩) ++ times.map fun t => some ⟨.empty, t⟩ :
    List (Option Core.Stamped)).toArray

#guard lateRound TOY (timed [0, 1000, 1000, 2001, 2001, 2002]) 3 == some 1
#guard revealed TOY (timed [0, 1000, 1000, 2001, 2001, 2002]) == 2
#guard ended TOY (timed [0, 1000, 1000, 2001, 2001, 2002]) == LATE
#guard challenge TOY 2 (timed [0, 1000, 1000, 2001]) == .empty
#guard ended TOY (timed [0, 1000, 1000, 2000, 2000, 2001]) == COMPLETE

private def signedAs (ended : String) : ByteArray :=
  (Json.mkObj [("session", Json.mkObj [("signed", Json.mkObj [("ended", .str ended),
    ("rounds", .arr #[(⟨1, 2, 1000, 2001, bytesOf 64 0⟩ : MemoryAttester.Round).toJson])])])]).compress.toUTF8

#guard match onTime (signedAs LATE) with
  | .error reason => reason == MemoryAttester.late 1 1000 2001
  | .ok _ => false
#guard (onTime (signedAs COMPLETE)).isOk

end PousVerifier.RunSpec
