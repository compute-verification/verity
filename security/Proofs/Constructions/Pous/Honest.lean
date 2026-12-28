import Proofs.Constructions.Pous.Algorithm
import Lms.Sign
import MemoryAttester.Session
import Properties.Pous.MemoryAttester

/-!
# PoUS, an honest run through Core's `play`, by evaluation

The smallest point the check admits: two blocks of 64 bits in one segment, one probe, a limit of 1,000 ns
(`Run.Point ⟨⟨64, 189, 2, 1⟩, 1, 1000⟩`), with setup's own honest store (`SetupProtocol.HONEST`). Every message is bytes,
each byte's first bit its least significant (`bitsOf`, `bytes?`), and `Boundary.bytes` reads them as the deployed check's
values: canonical JSON for the declaration, the header and the evidence, a big-endian index, a block's bytes.

The honest prover is two pure functions: `Prover.reply` answers an address with the stored block there, `Prover.relay`
wraps the attester's record with the store and its digest table. The attester's messages are its own inputs (Core's
`Answers.input`), computed from its coins and from what it received (`Attester`). The attester's key signs at one leaf
of an LMS tree at the deployed parameters (`Lms.deployed`), whose other nodes are fixed bytes: the check verifies a path,
not how the tree was made.

Everything below `/-! ## Evaluation -/` is evaluation (`#guard`), not proof.
-/

set_option autoImplicit false

namespace Verity.Constructions.Pous.Honest

open Rounds Rounds.Execution
open PousVerifier MemoryAttester MemoryAttester.Properties
open Lean (Json)

/-! ## Bytes as messages -/

/-- A byte string as a message, each byte's first bit its least significant. -/
def bitsOf (b : ByteArray) : Message := b.toList.flatMap fun x => List.ofFn fun i : Fin 8 => x.toNat.testBit i.val

/-- A message of whole bytes, each byte's first bit its least significant, read in one pass. -/
def bytes? (m : Message) : Option ByteArray :=
  let bit (b : Bool) (i : Nat) : Nat := if b then 2 ^ i else 0
  let rec go : List Bool → ByteArray → Option ByteArray
    | [], acc => some acc
    | b0 :: b1 :: b2 :: b3 :: b4 :: b5 :: b6 :: b7 :: rest, acc =>
      go rest (acc.push (UInt8.ofNat
        (bit b0 0 + bit b1 1 + bit b2 2 + bit b3 3 + bit b4 4 + bit b5 5 + bit b6 6 + bit b7 7)))
    | _, _ => none
  go m (ByteArray.emptyWithCapacity (m.length / 8))

def json? (m : Message) : Option Json := do (Core.canonicalJson (← bytes? m)).toOption

/-- Canonical JSON's bytes. -/
def text (j : Json) : ByteArray := ((Flock.canon j).toOption.getD "").toUTF8

/-- The declaration's JSON: the check's parameters and setup's public outputs. -/
def declarationJson (D : Declaration) : Json :=
  Json.mkObj [("params", D.params.toJson), ("setup", D.setup.toJson)]

/-- **The deployed boundary**: each message as the bytes the deployed code decodes. -/
def Boundary.bytes : Boundary where
  declaration m := do
    let j ← json? m
    pure ⟨← (RunProtocol.decodeParams (← (j.getObjVal? "params").toOption)).toOption,
      ← (Run.decodeSetup (← (j.getObjVal? "setup").toOption)).toOption⟩
  header m := do (ChallengePhaseCommitment.ofJson (← json? m)).toOption
  address m := do
    let b ← bytes? m
    if b.size = 8 then some (indexOf b) else none
  block := bytes?
  evidence m := do (RunProtocol.decodeEvidence (← bytes? m)).toOption

/-! ## The parties -/

def P : Party := "prover"
def W : Party := "attester"
def V : Party := "verifier"

/-- The private inputs: the prover's store, and the attester's header, record, addresses and clock readings. -/
inductive Req : Party → Type → Type
  | store : Req P Unit
  | header : Req W Message
  | record : Req W Message
  | address (j : Nat) : Req W Message
  | clock (j : Nat) : Req W (Nat × Nat)

/-- What the prover holds: setup's commitment, the encoded memory and its digest table. -/
structure Prover where
  commitment : SetupProtocol.Commitment
  store : Array (Array ByteArray)

def Prover.digests (σ : Prover) : ByteArray := σ.store.flatten.foldl (fun d b => d ++ blockDigest b) .empty

/-- The honest reply: the stored block at the address. -/
def Prover.reply (σ : Prover) (address : Message) : Option Message := do
  bitsOf (← σ.store.flatten[← Boundary.bytes.address address]?)

/-- The honest relay: the attester's record, with the store and its table, as the check's evidence. -/
def Prover.relay (σ : Prover) (record : Message) : Option Message := do
  let r ← (Run.decodeRecord (← json? record)).toOption
  some (bitsOf (text (RunProtocol.Evidence.toJson ⟨σ.digests, r, ⟨σ.commitment, σ.store⟩⟩)))

def filled (n : Nat) (b : UInt8) : ByteArray := ⟨Array.replicate n b⟩

/-- The auditor's device for one session of one probe: its coins, the session id, the record's salt and its key. -/
structure Attester where
  session : ByteArray
  coins : Coins
  limitNs : Nat
  blocks : Nat
  blockBytes : Nat
  binding : ByteArray
  recordSalt : ByteArray
  keyId : ByteArray
  seed : ByteArray

def Attester.index (A : Attester) : Nat :=
  ((sampleIndices A.coins.source A.session A.blocks 1).toOption.bind (·[0]?)).getD 0

def Attester.tree (A : Attester) : Option CoinTree :=
  (A.coins.commit A.session A.blocks #[A.index]).toOption.map (·.1)

def Attester.commitment (A : Attester) : ChallengePhaseCommitment :=
  match A.tree with
  | some t => ⟨A.session, t.root, t.key, A.blocks, 1, A.limitNs, A.blockBytes, A.binding⟩
  | none => default

/-- The one LMS signature, at leaf 0, of what the device signs for a record. -/
def Attester.signature (A : Attester) (record : ByteArray) : Lms.Signature :=
  let p := Lms.deployed
  let m := (memoryAttesterMessage A.keyId A.session record).toOption.getD .empty
  let C := p.hash (A.keyId ++ Lms.u32 0 ++ Lms.u16 0xFFFD ++ ⟨#[0xff]⟩ ++ A.seed)
  let a := Lms.digits p (Lms.messageHash p A.keyId 0 C m)
  let y := (List.range p.P).toArray.map fun i => Lms.chain p A.keyId 0 i (Lms.secret p A.keyId A.seed 0 i) 0 a[i]!
  ⟨0, C, y, Array.replicate p.H (filled 64 0)⟩

/-- The device's record of the session in which it observed `obs`, and its signature. -/
def Attester.signed (A : Attester) (obs : Observed) : SignedChallengePhase :=
  let c := A.commitment
  let rounds := #[(⟨0, A.index, obs.sendNs, obs.receiptNs, blockDigest obs.block⟩ : MemoryAttester.Round)]
  let ended := if obs.receiptNs - obs.sendNs ≤ A.limitNs then Flock.SessionCoins.COMPLETE else Flock.SessionCoins.LATE
  let record := (message c A.recordSalt ended rounds).toOption.getD .empty
  let sig := A.signature record
  let m := (memoryAttesterMessage A.keyId A.session record).toOption.getD .empty
  let pk := A.keyId ++ ((Lms.rootOf Lms.deployed A.keyId m sig).toOption.getD .empty)
  ⟨c, A.recordSalt, ended, rounds, LMS, pk, sig.encode⟩

def Attester.record (A : Attester) (obs : Observed) : Run.ChallengePhaseRecord :=
  ⟨A.signed obs, A.commitment, (A.tree.map fun t => #[t.openingAt 0 A.index]).getD #[]⟩

/-- The device's session as the device model reads it (`MemoryAttester.Properties.Run`). -/
def Attester.run (A : Attester) (obs : Observed) : Option MemoryAttester.Properties.Run :=
  A.tree.map fun t => ⟨t, A.recordSalt, A.limitNs, A.blockBytes, A.binding, [obs]⟩

/-! ## The point and the run -/

def POINT : Run.Point := ⟨⟨64, 189, 2, 1⟩, 1, 1000⟩

def prover : Prover :=
  { commitment := match SetupProtocol.commitment ((Flock.unhex SetupProtocol.COMMITMENT).toOption.getD .empty) with
      | .ok c => c
      | .error _ => ⟨.empty, .empty⟩
    store := #[(SetupProtocol.HONEST.mapM Flock.unhex).toOption.getD #[]] }

def setup : SetupProtocol.Public :=
  match SetupProtocol.check POINT.params prover.commitment prover.store with
  | .accept pub () => pub
  | _ => ⟨0, .empty, .empty, .empty⟩

def attester : Attester :=
  { session := filled 32 5, coins := Coins.of 1 (filled (coinBytes 1) 7), limitNs := 1000, blocks := 2, blockBytes := 8,
    binding := setup.root, recordSalt := filled RECORD_SALT_BYTES 9, keyId := filled 16 3, seed := filled 64 4 }

/-- The clock readings and the block the attester observes. -/
def observed (clock : Nat × Nat) (reply : Message) : Observed := ⟨clock.1, clock.2, (bytes? reply).getD .empty⟩

def addressBits : Message := bitsOf (Flock.be64 attester.index.toUInt64)

def declaration (key : ByteArray) : Declaration := ⟨⟨POINT, attester.session, #[key]⟩, setup⟩

/-- One run: the prover's replies and the attester's clock. The attester records what it received. -/
def answers (reply0 : Message) (clock : Nat × Nat) : Answers Req where
  prover := P
  input _ := fun
    | .store => some ()
    | .header => some (bitsOf (text attester.commitment.toJson))
    | .record => some (bitsOf (text (attester.record (observed clock reply0)).toJson))
    | .address _ => some addressBits
    | .clock _ => some clock
  reply j := if j = 0 then some reply0
    else prover.relay (bitsOf (text (attester.record (observed clock reply0)).toJson))

def run : Graph Req 1 :=
  graph Boundary.bytes 1 P W V Req.store Req.header Req.record (fun j => (Req.address j, 64)) (fun j => Req.clock j)
    (fun _ m => prover.reply m) (fun _ _ r => prover.relay r)

/-- The run's key, and its log and verdict. -/
def key (reply0 : Message) (clock : Nat × Nat) : ByteArray := (attester.signed (observed clock reply0)).publicKey

def played (reply0 : Message) (clock : Nat × Nat) : (Unit → Option Message) × Log :=
  (play (answers reply0 clock) run (fun _ => some (bitsOf (text (declarationJson (declaration (key reply0 clock))))))).run []

/-! ## Evaluation -/

def honestReply : Message := (prover.reply addressBits).getD []

def CLOCK : Nat × Nat := (100, 600)

def recordBits (reply0 : Message) (clock : Nat × Nat) : Message :=
  bitsOf (text (attester.record (observed clock reply0)).toJson)

/-- The honest run's messages, as `Transcript.log` orders them. -/
def transcript : Transcript 1 :=
  { declaration := bitsOf (text (declarationJson (declaration (key honestReply CLOCK))))
    header := bitsOf (text attester.commitment.toJson)
    probes := fun _ => ⟨some addressBits, some honestReply, some CLOCK, some [true]⟩
    record := recordBits honestReply CLOCK
    evidence := (prover.relay (recordBits honestReply CLOCK)).getD [] }

/-- Each party's turns numbered in order: the attester's header, address, test, conjunction and record are its turns
0 to 4, the prover's reply and relay 0 and 1, the verifier's conjunction and test 0 and 1. -/
def probeTurns : Fin 1 → Fin 3 → Nat := fun _ j => [1, 0, 2][j.val]!
def runTurns : Fin 6 → Nat := fun j => [0, 3, 0, 4, 1, 1][j.val]!

/-- `Transcript.RecordedAs`'s three facts about the device's session, as a test. -/
def recordedAs (t : Transcript 1) (s : MemoryAttester.Properties.Run) : Bool :=
  Boundary.bytes.header t.header == some s.commitment && s.coins.k == 1 &&
    ((t.probes 0).address.bind Boundary.bytes.address == some s.coins.indices[0]!) &&
    (((t.probes 0).reply.bind fun r => (bytes? r).bind fun b => (t.probes 0).clock.map fun c => (c.1, c.2, b)) ==
      (s.observed.map fun o => (o.sendNs, o.receiptNs, o.block)).head?) && s.observed.length == 1

/-! ## Evaluation -/

-- the deployed check accepts the honest case directly
#guard match RunProtocol.check SCHEMES (declaration (key honestReply CLOCK)).params setup
    ⟨prover.digests, attester.record (observed CLOCK honestReply), ⟨prover.commitment, prover.store⟩⟩ with
  | .accept out pt => !out.certified && pt.k == 1
  | _ => false
-- Core's `play` of the graph accepts the honest run
#guard (played honestReply CLOCK).1 () == some [true]
-- its log is `transcript`'s, each party's turns numbered in order
#guard (played honestReply CLOCK).2 == transcript.log P W V probeTurns runTurns (some [true])
-- the device's one session under the audit's id, its key the only trusted one, is this run
#guard (attester.run (observed CLOCK honestReply)).any fun s => recordedAs transcript s &&
  s.commitment.session == (declaration (key honestReply CLOCK)).params.sessionId
-- the wrong block, recorded by the attester as it received it, is refused by the deployed check
#guard (played (bitsOf (prover.store.flatten[1 - attester.index]!)) CLOCK).1 () == some [false]
-- a reply 1,500 ns after its address fails the attester's own test, and so Core's conjunction
#guard (played honestReply (100, 1600)).1 () == some [false]

end Verity.Constructions.Pous.Honest
