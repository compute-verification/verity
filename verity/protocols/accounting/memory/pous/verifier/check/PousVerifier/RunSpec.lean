/-
PoUS's run as a spec: the setup, the memory attester's challenge phase message by message, and the verifier's last
round, the run's check (`RunProtocol`) at the salt and the session the verifier flipped.
-/
module

public import PousVerifier.RunProtocol
meta import PousVerifier.RunProtocol

@[expose] public section

namespace PousVerifier.RunSpec

open Lean (Json)
open Flock MemoryAttester
open Flock.SessionCoins (COMPLETE)
open Core (Party Held Message Order Spec Hosted)

/-- The memory attester. -/
def ATTESTER : Party := .attester "memory"

/-! The device's functions the spec names. The prover's: `COMMIT` gives its commitment to `W`; `SETUP` gives the
setup's public outputs under the salt it is handed; `BLOCK` gives the block of `C*` the index it is handed names;
`EVIDENCE` gives the run's evidence around the session it is handed. The attester's: `SIGN` gives its signature of the
session id and the record's digest it is handed, as `{"public_key", "scheme", "signature"}`. -/

def COMMIT : String := "commit"

def SETUP : String := "setup"

def BLOCK : String := "block"

def EVIDENCE : String := "evidence"

def SIGN : String := "sign"

structure Params where
  point : Run.Point
  /-- The memory attesters' keys the verifier accepts a signature under. -/
  trusted : Array ByteArray
  /-- Exchanges before the first timed one, each for block 0 and with no deadline. -/
  warmups : Nat

def Params.toJson (p : Params) : Json :=
  Json.mkObj [("point", RunProtocol.pointJson p.point), ("trusted", .arr (p.trusted.map fun b => .str (Flock.hexOf b))),
    ("warmups", p.warmups)]

def decodeParams : Json → V Params :=
  exactly (fun j => do
    pure ⟨← Run.Point.ofJson (← J.get j "point" "params"), ← hexArr j "trusted" "params", ← J.nat j "warmups" "params"⟩)
    Params.toJson

/-! The places of the order's first rounds. -/

def W_AT : Nat := 0

def SALT_AT : Nat := 1

def SETUP_AT : Nat := 2

def SESSION_AT : Nat := 3

def COINS_AT : Nat := 4

def OPEN_AT : Nat := 5

/-- The place of exchange `i`'s index, the warm-ups first. Its answer is at the next place. -/
def exchangeAt (i : Nat) : Nat := 6 + 2 * i

/-- The place of the attester's record. Its signature is at the next place, and the evidence after it. -/
def recordAt (pp : Params) : Nat := exchangeAt (pp.warmups + pp.point.k)

def SESSION_ID : Nat := 32

def SOURCE : Nat := 64

def INDEX : Nat := 8

/-- The fresh bytes the attester flips for a session of `k` rounds: its coins' source, the coin tree's key, a salt
for each coin, and its record's salt. -/
def coinBytes (k : Nat) : Nat := SOURCE + HM96.keyBytes + k * HM96.saltBytes + RECORD_SALT_BYTES

def sessionOf (held : Held) : ByteArray := (held.bytes SESSION_AT).extract 0 SESSION_ID

structure Flipped where
  source : ByteArray
  key : ByteArray
  salts : Array ByteArray
  recordSalt : ByteArray

def Flipped.of (k : Nat) (bytes : ByteArray) : Flipped :=
  let saltsAt := SOURCE + HM96.keyBytes
  let key := bytes.extract SOURCE saltsAt
  let top := HM96.keyBytes - 1
  { source := bytes.extract 0 SOURCE
    -- a coin tree's key has its top bit zero (`checkKey`)
    key := key.set! top (key.get! top &&& 0x7f)
    salts := (Array.range k).map fun j =>
      bytes.extract (saltsAt + j * HM96.saltBytes) (saltsAt + (j + 1) * HM96.saltBytes)
    recordSalt := bytes.extract (saltsAt + k * HM96.saltBytes) (saltsAt + k * HM96.saltBytes + RECORD_SALT_BYTES) }

/-- The challenge phase as the attester holds it after its coins. -/
structure Phase where
  /-- What it opens the phase with. -/
  commitment : ChallengePhaseCommitment
  tree : CoinTree
  recordSalt : ByteArray

/-- The attester's challenge phase: the session id and the setup's root are the verifier's, the coins its own. -/
def phase (pp : Params) (held : Held) : V Phase := do
  let named := held.bytes SESSION_AT
  let session := sessionOf held
  let flipped := Flipped.of pp.point.k (held.bytes COINS_AT)
  let q := pp.point.params
  let tree ← CoinTree.draw flipped.source session q.blocks pp.point.k flipped.key flipped.salts
  pure {
    commitment := ⟨session, tree.root, flipped.key, q.blocks, pp.point.k, pp.point.limitNs, q.blockBytes,
      named.extract SESSION_ID named.size⟩
    tree, recordSalt := flipped.recordSalt }

/-- The attester's coins, which it sends no one: its fresh bytes, and after them the index of each timed round, which
it derives from them once. -/
def coins (pp : Params) : Message Unit :=
  { sender := ATTESTER, receivers := [], size := coinBytes pp.point.k + pp.point.k * INDEX
    randomness := coinBytes pp.point.k
    compute := fun view => do
      let flipped := Flipped.of pp.point.k view.randomness
      let indices ← sampleIndices flipped.source (sessionOf view.held) pp.point.params.blocks pp.point.k
      pure (indices.foldl (fun bytes i => bytes ++ Flock.be64 i.toUInt64) view.randomness) }

/-- The block the attester names in timed round `j`, as it sends it. -/
def index (pp : Params) (j : Nat) (held : Held) : ByteArray :=
  let first := coinBytes pp.point.k + j * INDEX
  (held.bytes COINS_AT).extract first (first + INDEX)

/-- The party's timestamp of entry `i`. -/
def stamp (held : Held) (i : Nat) : Nat := (held[i]?.join.map (·.time)).getD 0

/-- The timed rounds' records, from the attester's own timestamps: when it sent each index and when it received each
block. -/
def rounds (pp : Params) (held : Held) (tree : CoinTree) : Array MemoryAttester.Round :=
  (Array.range pp.point.k).map fun j =>
    let place := exchangeAt (pp.warmups + j)
    ⟨j, tree.indices[j]!, stamp held place, stamp held (place + 1), MemoryAttester.blockDigest (held.bytes (place + 1))⟩

def text (j : Json) : V ByteArray := do pure (← Flock.canon j).toUTF8

/-- The attester's record of a complete phase: its salt, each timed round and each coin's opening. -/
def record (pp : Params) (held : Held) : V ByteArray := do
  let ph ← phase pp held
  text (Json.mkObj [("ended", .str COMPLETE),
    ("openings", .arr ((Array.range pp.point.k).map fun j => (ph.tree.opening j).toJson)),
    ("rounds", .arr ((rounds pp held ph.tree).map MemoryAttester.Round.toJson)), ("salt", .str (Flock.hexOf ph.recordSalt))])

/-- What the attester's device signs: the session id, then the record's digest (`message`). -/
def signed (pp : Params) (held : Held) : V ByteArray := do
  let ph ← phase pp held
  pure (ph.commitment.session ++ (← MemoryAttester.message ph.commitment ph.recordSalt COMPLETE (rounds pp held ph.tree)))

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

def COMMITTED : String := "pous: the setup's commitment to W is not the prover's first message"

def SALTED : String := "pous: the setup's salt is not the one the verifier flipped"

/-- The run's case as the check reads it, from what the verifier holds: the check's params at the session the
verifier flipped, the setup's public outputs and the evidence the prover relayed. -/
def case (pp : Params) (held : Held) : V (ByteArray × ByteArray × ByteArray) := do
  pure (← text (RunProtocol.Params.toJson ⟨pp.point, sessionOf held, pp.trusted⟩), held.bytes SETUP_AT,
    held.bytes (recordAt pp + 2))

/-- **The last round.** The setup's public outputs name the commitment the prover sent first and the salt the
verifier flipped after it, and `P`'s check (`RunProtocol.check` under `P`'s signature schemes) accepts the run's `case`
and publishes the statement `x`. -/
def check (P : Core.Protocol) (pp : Params) (x : Json) (held : Held) : V Unit := do
  let pub ← RunProtocol.decodeCommitment (held.bytes SETUP_AT)
  if pub.commitment != held.bytes W_AT then throw COMMITTED
  if pub.salt != held.bytes SALT_AT then throw SALTED
  let (params, setup, evidence) ← case pp held
  Core.Protocol.accepted (P.answer params setup evidence) x

/-- A message of the attester's to the prover that Lean computes whole. -/
def fromAttester (compute : Held → V ByteArray) : Message Unit :=
  { sender := ATTESTER, receivers := [.prover], size := Core.Protocol.MOST, exact := false,
    compute := fun view => compute view.held }

/-- One exchange: the attester names a block, and the prover's device answers with it, by `deadline` on the
attester's clock after it sent the index. -/
def exchange (pp : Params) (index : Held → ByteArray) (deadline : Option Nat) (next : Order Unit) : Order Unit :=
  .round { sender := ATTESTER, receivers := [.prover], size := INDEX
           compute := fun view => pure (index view.held) } fun _ =>
  .round { sender := .prover, receivers := [ATTESTER], size := pp.point.params.blockBytes, deadline,
           program := some BLOCK, compute := fun view => pure (view.held.bytes (view.held.size - 1)) } fun _ =>
  next

def exchanges (pp : Params) (count : Nat) (index : Nat → Held → ByteArray) (deadline : Option Nat)
    (next : Order Unit) : Order Unit :=
  (List.range count).foldr (fun i rest => exchange pp (index i) deadline rest) next

/-- **PoUS's order.** The prover sends its commitment to `W`. The verifier flips the setup's salt. The prover sends
the setup's public outputs under that salt. The verifier flips the session id and sends it with the setup's root to
the attester and the prover. The attester flips its coins, which it sends no one, and opens the phase with its
commitment to them. After the warm-ups, in each of the `k` timed rounds the attester names a block and the prover
answers with it within `limitNs`. The attester sends its record and then its signature of it, the prover sends the
verifier the evidence, and the verifier's bit is `check`. -/
def order (P : Core.Protocol) (pp : Params) (x : Json) : Order Unit :=
  .round { sender := .prover, receivers := [.verifier], size := SetupProtocol.W_COMMITMENT_BYTES,
           program := some COMMIT, compute := fun _ => pure .empty } fun _ =>
  .round (.random .verifier [.prover] Run.SALT) fun _ =>
  .round { sender := .prover, receivers := [.verifier], size := Core.Protocol.MOST, exact := false,
           program := some SETUP, compute := fun view => pure (view.held.bytes SALT_AT) } fun _ =>
  .round { sender := .verifier, receivers := [ATTESTER, .prover], size := SESSION_ID + Merkle.DIGEST,
           randomness := SESSION_ID,
           compute := fun view => do
             pure (view.randomness ++ (← RunProtocol.decodeCommitment (view.held.bytes SETUP_AT)).root) } fun _ =>
  .round (coins pp) fun _ =>
  .round (fromAttester fun held => do text (← phase pp held).commitment.toJson) fun _ =>
  exchanges pp pp.warmups (fun _ _ => Flock.be64 0) none <|
  exchanges pp pp.point.k (index pp) (some pp.point.limitNs) <|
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
commitment as the verifier checks it. The last round refuses a setup that names another commitment or another salt. -/

private def TOY : Params := ⟨⟨⟨64, 3, 4, 1⟩, 3, 1000⟩, #[], 1⟩

private def bytesOf (n : Nat) (b : UInt8) : ByteArray := ⟨Array.replicate n b⟩

private def NAMED : Held := #[none, none, none, some ⟨bytesOf SESSION_ID 5 ++ bytesOf Merkle.DIGEST 6, 0⟩]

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

#guard opens (bytesOf (coinBytes TOY.point.k) 0xff)
#guard opens (bytesOf (coinBytes TOY.point.k) 0x01)

private def verifierHeld (w salt : ByteArray) (pub : SetupProtocol.Public) : Held :=
  #[some ⟨w, 0⟩, some ⟨salt, 0⟩, some ⟨(Flock.canon pub.toJson).toOption.getD "" |>.toUTF8, 0⟩]

private def refusal (result : V Unit) : Option String :=
  match result with
  | .error reason => some reason
  | .ok () => none

private def PUB : SetupProtocol.Public := ⟨4, bytesOf 64 1, bytesOf 64 2, bytesOf Run.SALT 3⟩

#guard refusal (check RunProtocol.testProtocol TOY .null (verifierHeld (bytesOf 64 9) PUB.salt PUB)) == some COMMITTED
#guard refusal (check RunProtocol.testProtocol TOY .null (verifierHeld PUB.commitment (bytesOf Run.SALT 9) PUB)) ==
  some SALTED

end PousVerifier.RunSpec
