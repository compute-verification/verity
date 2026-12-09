/-
One run of Flock, the argument system, as a spec: the prover's wire requests as its device's programs, the verifier's
coin tree flipped in its own rounds and opened round by round, or sampled and opened by its device, the challenger, and
the verifier's last round `Flock.Zk.verify` on the record it builds from what it holds.
-/
module

public import CoreProtocol.Host
public import Flock.KnownRead
public import Flock.Refusals
public import Flock.WitnessZk
public import Flock.ZkServer.Coins
public import Flock.ZkServer.SessionPlan
public import Spot.ChallengerTrees
meta import CoreProtocol.Host
meta import Flock.KnownRead
meta import Flock.Refusals
meta import Flock.WitnessZk
meta import Flock.ZkServer.Coins
meta import Flock.ZkServer.SessionPlan
meta import Spot.ChallengerTrees

@[expose] public section

namespace VStar.FlockRun

open Lean (Json)
open Flock
open Core (Party Held Message Order Spec Hosted)

def ID : String := "verity/flock-run/v1"

/-- Flock's run with the coin tree of the verifier's device (`Source.device`). -/
def ID_DEVICE : String := "verity/flock-run/device/v1"

def MOST : Nat := 2 ^ 40

/-- The most bytes one message's randomness flips (the runtime's `MAX_COINS`). -/
def FLIP : Nat := 2 ^ 16

/-! The prover's device's functions. `FILE` gives the bytes of the statement's files, concatenated in the statement's
order, at the offset and length it is handed (`be64 offset ‖ be64 length`). `NEXT` writes the verifier's answer it is
handed (nothing, for the first request) to the prover's connection and gives the prover's next request, the frame's
bytes without their length; the device answers the prover's `Ping`s itself, and they reach no one. -/

def FILE : String := "file"

def NEXT : String := "next"

/-! Refusals by name. -/

/-- The prover's request is not the one the order has at its place. -/
def REQUEST : String := "FLOCK-RUN-REQUEST: "

/-- The files the prover sent are not the statement's. -/
def FILES : String := "FLOCK-RUN-FILES: "

/-- The statement's shape is not the setup's: its `Hello`, or the rounds of its rep streams. -/
def SHAPE : String := "FLOCK-RUN-SHAPE: "

structure Params where
  /-- The statement's tags, by name (`Tags.byName?`). -/
  tags : String
  /-- The most bytes of the statement's files one message carries. -/
  chunk : Nat
  deriving Inhabited

def Params.toJson (p : Params) : Json := Json.mkObj [("chunk", Lean.toJson p.chunk), ("tags", Json.str p.tags)]

def decodeParams (j : Json) : V Params := do
  let p : Params := ⟨← J.str j "tags" "params", ← J.nat j "chunk" "params"⟩
  if p.chunk == 0 then throw "params.chunk is 0"
  if (Tags.byName? p.tags).isNone then throw s!"params.tags: no tags {p.tags}"
  pure p

/-- A file of the statement: its name, size and SHA-512. The first four are the circuit, the public file, the partition and
the program; any after them are lookup tables, by their names. -/
structure File where
  name : String
  bytes : Nat
  sha512 : ByteArray
  deriving Inhabited, BEq

/-- **The statement**: its files; the sample its units are, none or the object a record's `unit_draw` holds; and what
the live run reads of the setup at that sample before it holds the files: the link points' `m`, and the shape of each
rep stream's rounds (the table's `m`, `kLog` and claims, `Session.repCoins`). -/
structure Statement where
  files : Array File
  sample : Option Json
  mPts : Nat
  m : Nat
  kLog : Nat
  claims : Nat
  deriving Inhabited

def Statement.toJson (x : Statement) : Json :=
  Json.mkObj [("claims", Lean.toJson x.claims),
    ("files", Json.arr (x.files.map fun f => Json.mkObj [("bytes", Lean.toJson f.bytes), ("name", Json.str f.name),
      ("sha512", Json.str (hexOf f.sha512))])),
    ("k_log", Lean.toJson x.kLog), ("m", Lean.toJson x.m), ("m_pts", Lean.toJson x.mPts),
    ("sample", x.sample.getD Json.null)]

def decodeStatement (j : Json) : V Statement := do
  let files ← (← J.arr j "files" "statement").mapM fun f => do
    pure (⟨← J.str f "name" "statement.files", ← J.nat f "bytes" "statement.files",
      ← unhex (← J.str f "sha512" "statement.files")⟩ : File)
  if files.size < 4 then throw "statement.files: fewer than the circuit, the public file, the partition and the program"
  let sample := match j.getObjVal? "sample" with
    | .ok Json.null => none
    | .ok d => some d
    | .error _ => none
  pure ⟨files, sample, ← J.nat j "m_pts" "statement", ← J.nat j "m" "statement", ← J.nat j "k_log" "statement",
    ← J.nat j "claims" "statement"⟩

def tagsOf (pp : Params) : Tags := (Tags.byName? pp.tags).getD default

/-- The run's one table. -/
def table (pp : Params) : String := (tagsOf pp).table

def coinSpec (pp : Params) : CoinTree.Spec := Zk.coinSpec #[table pp]

/-- The link points' coins: the one round of the stream named `session`. -/
def links (x : Statement) : Nat := 2 * x.mPts

/-- Each rep stream's rounds' coin counts. -/
def repPlan (pp : Params) (x : Statement) : Array Nat :=
  (ZkServer.Session.repCoins (tagsOf pp).wideLeaf x.m x.kLog x.claims).toOption.getD #[]

/-! The wire, as the prover's `flock-live` speaks it: a frame is its tag, then its fields; a field of bytes is `u32le` of
its length, then the bytes. -/

def u32le (n : Nat) : ByteArray := le32 n.toUInt32

def put (b : ByteArray) : ByteArray := u32le b.size ++ b

def OK : ByteArray := ⟨#[1]⟩

/-- The answer to `Register`, `Resp` tag 6 with the sample's text: the statement's sample in canonical JSON, or `null`
where the run samples no units. -/
def sampleFrame (x : Statement) : V ByteArray := do
  pure (⟨#[6]⟩ ++ put (← canon (x.sample.getD Json.null)).toUTF8)

/-- `Resp::Coins` of the bytes `b`, whole words. -/
def coinsFrame (b : ByteArray) : ByteArray := ⟨#[2]⟩ ++ u32le (b.size / 16) ++ b

/-- A frame's fields, read in order from `at`. -/
structure Cursor where
  b : ByteArray
  at_ : Nat

def Cursor.u32 (c : Cursor) : Option (Nat × Cursor) :=
  if c.at_ + 4 ≤ c.b.size then some ((u32OfLE c.b c.at_).toNat, { c with at_ := c.at_ + 4 }) else none

def Cursor.u64 (c : Cursor) : Option (Nat × Cursor) :=
  if c.at_ + 8 ≤ c.b.size then some ((u64OfLE c.b c.at_).toNat, { c with at_ := c.at_ + 8 }) else none

def Cursor.bytes (c : Cursor) : Option (ByteArray × Cursor) := do
  let (n, c) ← c.u32
  if c.at_ + n ≤ c.b.size then some (c.b.extract c.at_ (c.at_ + n), { c with at_ := c.at_ + n }) else none

def Cursor.str (c : Cursor) : Option (String × Cursor) := do
  let (b, c) ← c.bytes
  pure (← String.fromUTF8? b, c)

def Cursor.done (c : Cursor) : Bool := c.at_ == c.b.size

/-- The frame `b` when its tag is `tag`, at its first field. -/
def fields (tag : UInt8) (b : ByteArray) : Option Cursor :=
  if b.size ≥ 1 && b.get! 0 == tag then some ⟨b, 1⟩ else none

def isRegister (b : ByteArray) : Bool := b == ⟨#[10]⟩

def isFinish (b : ByteArray) : Bool := b == ⟨#[6]⟩

def helloText (b : ByteArray) : Option String := do
  let (s, c) ← (← fields 1 b).str
  if c.done then some s else none

def linkBytes (b : ByteArray) : Option ByteArray := do
  let (y, c) ← (← fields 2 b).bytes
  if c.done then some y else none

structure Open where
  stream : String
  parent : String
  label : String
  at_ : Nat

def openOf (b : ByteArray) : Option Open := do
  let c ← fields 3 b
  let (stream, c) ← c.str
  let (parent, c) ← c.str
  let (label, c) ← c.str
  let (at_, c) ← c.u64
  if c.done then some ⟨stream, parent, label, at_⟩ else none

structure RoundReq where
  stream : String
  content : ByteArray
  n : Nat

def roundOf (b : ByteArray) : Option RoundReq := do
  let c ← fields 4 b
  let (stream, c) ← c.str
  let (content, c) ← c.bytes
  let (n, c) ← c.u32
  if c.done then some ⟨stream, content, n⟩ else none

structure ProofReq where
  table : String
  rep : Nat
  bytes : ByteArray

def proofOf (b : ByteArray) : Option ProofReq := do
  let c ← fields 5 b
  let (table, c) ← c.str
  let (rep, c) ← c.u32
  let (bytes, c) ← c.bytes
  if c.done then some ⟨table, rep, bytes⟩ else none

structure Commit where
  rootF : ByteArray
  roots : Array (String × ByteArray)
  publics : Array (String × ByteArray)

def namedList (c : Cursor) : Option (Array (String × ByteArray) × Cursor) := do
  let (n, c) ← c.u32
  let mut c := c
  let mut out := #[]
  for _ in [0:n] do
    let (s, c') ← c.str
    let (b, c') ← c'.bytes
    out := out.push (s, b)
    c := c'
  pure (out, c)

def commitOf (b : ByteArray) : Option Commit := do
  let c ← fields 7 b
  let (rootF, c) ← c.bytes
  let (roots, c) ← namedList c
  let (publics, c) ← namedList c
  if c.done then some ⟨rootF, roots, publics⟩ else none

/-! The coin tree (`coin-tree/hm96-sha512/v2`), built by the verifier from its coins: the tree's key, then for each
stream and each of its rounds the round's block of coins and its salt, in that order. -/

def KEY : Nat := 256

def SALT : Nat := 192

def NODE : Nat := 64

def rounds (ct : CoinTree.Spec) : Nat := 2 ^ ct.roundsLog

def streamsPadded (ct : CoinTree.Spec) : Nat := Nat.nextPowerOfTwo ct.streams.size

/-- One round's coins and salt. -/
def roundBytes (ct : CoinTree.Spec) : Nat := 16 * ct.block + SALT

def coinBytes (ct : CoinTree.Spec) : Nat := KEY + ct.streams.size * rounds ct * roundBytes ct

/-- Where round `r` of stream `s` starts in the coins. -/
def roundAt (ct : CoinTree.Spec) (s r : Nat) : Nat := KEY + (s * rounds ct + r) * roundBytes ct

def coinMessages (ct : CoinTree.Spec) : Nat := (coinBytes ct + FLIP - 1) / FLIP

def flipSize (ct : CoinTree.Spec) (i : Nat) : Nat := min FLIP (coinBytes ct - i * FLIP)

/-- The tree the verifier keeps: every leaf in stream-then-round order, the streams' tops padded to a power of two, and
the root. -/
def treeBytes (ct : CoinTree.Spec) : Nat := (ct.streams.size * rounds ct + streamsPadded ct + 1) * NODE

def keyOf (coins : ByteArray) : ByteArray :=
  let k := coins.extract 0 KEY
  k.set! (KEY - 1) (k.get! (KEY - 1) &&& 0x7f)

def tagB (name : String) : ByteArray := ⟨(ZkServer.Coins.tag name).toArray⟩

def u32be (n : Nat) : ByteArray := ⟨(ZkServer.Coins.u32be n).toArray⟩

/-- `SHA-512(ν ‖ m)`. -/
def hk (ν m : ByteArray) : ByteArray := Sha512.hash (ν ++ m)

/-- `T_lo` of the block `b` (`16·hi` bytes or more) whose `T_hi` is `t`. -/
def chainOf (ν b : ByteArray) (lo hi : Nat) (t : ByteArray) : ByteArray := Id.run do
  let chain := tagB "chain"
  let mut t := t
  for j in [0:hi - lo] do
    let i := hi - 1 - j
    t := hk ν (chain ++ b.extract (16 * i) (16 * i + 16) ++ t)
  return t

def tail (ν : ByteArray) : ByteArray := hk ν (tagB "tail")

def leafOf (ν key : ByteArray) (s r : Nat) (t0 y : ByteArray) : ByteArray :=
  let x := hk ν (tagB "round" ++ u32be s ++ u32be r ++ t0)
  let m := Hm96.sha512.mask key y
  let mixed : ByteArray := ⟨(Array.range NODE).map fun i => x.get! i ^^^ m.get! i⟩
  hk ν (Hm96.sha512.leafPrefix key ++ mixed ++ hk ν (Hm96.pad Hm96.sha512.saltTag Hm96.sha512.block ++ y))

/-- The levels above `leaves`, a power of two of them, each node `H_ν(left ‖ right)`: the leaves first, the root last. -/
def levels (ν : ByteArray) (leaves : Array ByteArray) : Array (Array ByteArray) := Id.run do
  let mut out := #[leaves]
  let mut lv := leaves
  for _ in [0:leaves.size] do
    if lv.size ≤ 1 then break
    lv := (Array.range (lv.size / 2)).map fun i => hk ν (lv[2 * i]! ++ lv[2 * i + 1]!)
    out := out.push lv
  return out

def pathOf (lvs : Array (Array ByteArray)) (j : Nat) : ByteArray := Id.run do
  let mut out := ByteArray.empty
  let mut j := j
  for lv in lvs.pop do
    out := out ++ lv[j ^^^ 1]!
    j := j / 2
  return out

def node (b : ByteArray) (i : Nat) : ByteArray := b.extract (i * NODE) ((i + 1) * NODE)

/-- The verifier's tree over its coins `coins` under the prover's nonce `ν` (`treeBytes`). -/
def tree (ct : CoinTree.Spec) (ν coins : ByteArray) : ByteArray := Id.run do
  let key := keyOf coins
  let t := tail ν
  let mut leaves := ByteArray.empty
  let mut tops := #[]
  for s in [0:ct.streams.size] do
    let mut ls := #[]
    for r in [0:rounds ct] do
      let at_ := roundAt ct s r
      let b := coins.extract at_ (at_ + 16 * ct.block)
      let y := coins.extract (at_ + 16 * ct.block) (at_ + roundBytes ct)
      let leaf := leafOf ν key s r (chainOf ν b 0 ct.block t) y
      ls := ls.push leaf
      leaves := leaves ++ leaf
    tops := tops.push (levels ν ls).back!.back!
  let padded := tops ++ Array.replicate (streamsPadded ct - tops.size) (hk ν (tagB "pad"))
  return leaves ++ padded.foldl (· ++ ·) .empty ++ (levels ν padded).back!.back!

def rootOf (ct : CoinTree.Spec) (tr : ByteArray) : ByteArray := node tr (ct.streams.size * rounds ct + streamsPadded ct)

/-- `Hello`'s answer: the root's 4 words, then the key's 16. -/
def answerOf (ct : CoinTree.Spec) (coins tr : ByteArray) : ByteArray := coinsFrame (rootOf ct tr ++ keyOf coins)

/-- The opening of `n` coins of stream `s`'s round `r`: the coins, `T_n`, the salt, the path through the round's subtree
and then the streams' tree. -/
def openingFrom (ct : CoinTree.Spec) (ν b y tr : ByteArray) (s r n : Nat) : ByteArray :=
  let ls := (Array.range (rounds ct)).map fun k => node tr (s * rounds ct + k)
  let tops := (Array.range (streamsPadded ct)).map fun k => node tr (ct.streams.size * rounds ct + k)
  coinsFrame (b.extract 0 (16 * n) ++ chainOf ν b n ct.block (tail ν) ++ y ++ pathOf (levels ν ls) r ++
    pathOf (levels ν tops) s)

def openingOf (ct : CoinTree.Spec) (ν coins tr : ByteArray) (s r n : Nat) : ByteArray :=
  let at_ := roundAt ct s r
  openingFrom ct ν (coins.extract at_ (at_ + 16 * ct.block)) (coins.extract (at_ + 16 * ct.block) (at_ + roundBytes ct))
    tr s r n

/-! The order. -/

/-- The statement's files, cut into messages of `chunk` bytes: each one's offset and length. -/
def chunks (pp : Params) (x : Statement) : Array (Nat × Nat) :=
  let total := x.files.foldl (· + ·.bytes) 0
  (Array.range ((total + pp.chunk - 1) / pp.chunk)).map fun i => (i * pp.chunk, min pp.chunk (total - i * pp.chunk))

structure Places where
  files : Nat
  register : Nat
  hello : Nat
  coins : Nat
  tree : Nat
  answer : Nat
  commit : Nat
  link : Nat
  /-- Each rep's `Open`. -/
  opens : Array Nat
  /-- Each rep's first round's request; its `j`-th is `2 j` after it, each opening right after its request. -/
  rounds : Array Nat
  proofs : Array Nat
  finish : Nat

/-- Where the run's coin tree comes from. -/
inductive Source where
  /-- The verifier flips the tree's key and every round's coins and salts in its own rounds, and keeps the tree. -/
  | own
  /-- The verifier's device, the challenger: it samples the tree under the prover's nonce (`TREE`) and opens each round
  after what the round follows (`OPEN`), so the verifier holds no coin before its opening. -/
  | device
  deriving BEq, Inhabited

/-- The verifier's device's function that samples the coin tree, of `{"nonce", "spec"}`: `Hello`'s answer, the tree's
root and key (`answerOf`'s form). -/
def TREE : String := "tree"

/-- The verifier's device's function that opens a round, of `{"after", "n", "round", "stream", "tree"}`: the opening
(`openingFrom`'s form). -/
def OPEN : String := "tree-open"

/-- The places of the order's messages (`orderBy src`): with the device's tree, `Hello`'s answer follows `Hello`. -/
def placesBy (src : Source) (pp : Params) (x : Statement) : Places :=
  let ct := coinSpec pp
  let register := (chunks pp x).size
  let hello := register + 2
  let coins := hello + 1
  let tree := coins + coinMessages ct
  let answer := match src with
    | .own => tree + 1
    | .device => hello + 1
  let open0 := answer + 1
  let commit := open0 + 2
  let link := commit + 2
  let open1 := link + 2 + 2 * (repPlan pp x).size
  let proof0 := open1 + 2 + 2 * (repPlan pp x).size
  { files := 0, register, hello, coins, tree, answer, commit, link, opens := #[open0, open1],
    rounds := #[link + 2, open1 + 2], proofs := #[proof0, proof0 + 2], finish := proof0 + 4 }

/-- The places of the order's messages (`order`). -/
def places : Params → Statement → Places := placesBy .own

/-- Rep `k`'s `j`-th round's request. -/
def Places.round (p : Places) (k j : Nat) : Nat := p.rounds[k]! + 2 * j

/-- The coins the verifier flipped, `len` bytes from `at_`, across its coin messages. -/
def coinSlice (p : Places) (held : Held) (at_ len : Nat) : ByteArray := Id.run do
  let mut out := ByteArray.empty
  let mut o := at_
  while out.size < len do
    let msg := held.bytes (p.coins + o / FLIP)
    if msg.size == 0 then break
    let piece := msg.extract (o % FLIP) (min msg.size (o % FLIP + (len - out.size)))
    if piece.size == 0 then break
    out := out ++ piece
    o := o + piece.size
  return out

def nonceOf (p : Places) (held : Held) : V ByteArray := do
  let some h := helloText (held.bytes p.hello) | throw s!"{REQUEST}the prover's Hello is not a Hello"
  match ZkServer.Coins.Hello.parse h with
  | .ok h => pure ⟨h.nonce.toArray⟩
  | .error e => throw e

/-- The coins of stream `s`'s round `r`, opened under the tree the verifier keeps. -/
def opening (pp : Params) (p : Places) (held : Held) (s r n : Nat) : V ByteArray := do
  let ct := coinSpec pp
  let at_ := roundAt ct s r
  pure (openingFrom ct (← nonceOf p held) (coinSlice p held at_ (16 * ct.block))
    (coinSlice p held (at_ + 16 * ct.block) SALT) (held.bytes p.tree) s r n)

/-- The verifier refuses unless its held entry `i`, the prover's request, is the order's `what`. -/
def expect (held : Held) (i : Nat) (what : String) (ok : ByteArray → Bool) : V Unit :=
  if ok (held.bytes i) then pure () else throw s!"{REQUEST}the prover's request at {i} is not {what}"

/-- A message of the prover's to the verifier: its device's `NEXT`, handed the verifier's answer at `prev`. Before it, the
prover's own check of that answer (`check`), which aborts it by name. -/
def request (prev : Option Nat) (check : Held → V Unit := fun _ => pure ()) : Message Unit :=
  { sender := .prover, receivers := [.verifier], size := MOST, exact := false, program := some NEXT,
    compute := fun view => do
      check view.held
      pure ((prev.map view.held.bytes).getD .empty) }

/-- A message of the verifier's to the prover, of exactly `size` bytes. -/
def answer (size : Nat) (compute : Held → V ByteArray) : Message Unit :=
  { sender := .verifier, receivers := [.prover], size, compute := fun view => compute view.held }

/-- The prover's check of `Hello`'s answer (`Coins.answer`): the root, the key, and the nonce its own `Hello` sent. -/
def answered (p : Places) (held : Held) : V (ByteArray × ByteArray × ByteArray) := do
  let ν ← nonceOf p held
  match ZkServer.Coins.answer (held.bytes p.answer).data.toList with
  | .ok (key, root) => pure (ν, key, ⟨root.toArray⟩)
  | .error e => throw e

/-- The prover's check of the opening at `i`, of `n` coins of stream `s`'s round `r` (`Coins.check`). -/
def opened (pp : Params) (p : Places) (s r n i : Nat) (held : Held) : V Unit := do
  let (ν, key, root) ← answered p held
  match ZkServer.Coins.check (coinSpec pp) ν.data.toList key root.data.toList s r n (held.bytes i).data.toList with
  | .ok _ => pure ()
  | .error e => throw s!"{ZkServer.Coins.STOP}{e}"

def openingSize (ct : CoinTree.Spec) (n : Nat) : Nat := 5 + 16 * ZkServer.Coins.openingWords ct n

/-- What the verifier hands its device for `Hello`'s answer (`TREE`): the prover's nonce and the tree's spec. -/
def treeAsked (pp : Params) (p : Places) (held : Held) : V ByteArray := do
  let ν ← nonceOf p held
  pure (← canon (Json.mkObj [("nonce", Json.str (hexOf ν)), ("spec", (coinSpec pp).toJson)])).toUTF8

/-- What the verifier hands its device for the opening of `n` coins of stream `s`'s round `r` after `after` (`OPEN`),
under the tree `Hello`'s answer names. -/
def openAsked (pp : Params) (p : Places) (held : Held) (s r n : Nat) (after : ByteArray) : V ByteArray := do
  let (_, _, root) ← answered p held
  pure (← canon (Json.mkObj [("after", Json.str (hexOf after)), ("n", Lean.toJson n), ("round", Lean.toJson r),
    ("stream", Json.str ((coinSpec pp).streams[s]?.getD "")), ("tree", Json.str (hexOf root))])).toUTF8

/-- `Hello`'s answer: the root and key of the tree the verifier keeps, or its device's (`TREE`). -/
def helloAnswer (src : Source) (pp : Params) (p : Places) : Message Unit :=
  match src with
  | .own => answer 325 fun held => pure (answerOf (coinSpec pp) (coinSlice p held 0 KEY) (held.bytes p.tree))
  | .device => { answer 325 (treeAsked pp p) with program := some TREE }

/-- The verifier's opening of `n` coins of stream `s`'s round `r`, after its check `asked` of the prover's request:
under the tree it keeps, or by its device (`OPEN`) after `after`. -/
def openingBy (src : Source) (pp : Params) (p : Places) (s r n : Nat) (asked : Held → V Unit)
    (after : Held → V ByteArray) : Message Unit :=
  let size := openingSize (coinSpec pp) n
  match src with
  | .own => answer size fun held => do asked held; opening pp p held s r n
  | .device => { answer size (fun held => do asked held; openAsked pp p held s r n (← after held)) with program := some OPEN }

/-- What the link points are opened after: `Spot.Challenger.linkAfter` of the prover's `Commit`. -/
def linkAfterOf (p : Places) (held : Held) : V ByteArray := do
  let some c := commitOf (held.bytes p.commit) | throw s!"{REQUEST}the prover's Commit is not a Commit"
  pure (Spot.Challenger.linkAfter c.rootF c.roots)

/-- What rep `k`'s round `j` is opened after: the SHA-512 of the prover's content of the round. -/
def roundAfterOf (p : Places) (k j : Nat) (held : Held) : V ByteArray := do
  let some r := roundOf (held.bytes (p.round k j)) | throw s!"{REQUEST}rep {k} round {j} is not a Round"
  pure (Sha512.hash r.content)

def OPEN_SIZE : Nat := 1

/-- Rep `k`'s rounds, each the prover's `Round` and the verifier's opening of its coins; the first request's check is
`first`, each after it checks the opening before it. -/
def repRoundsBy (src : Source) (pp : Params) (x : Statement) (p : Places) (k : Nat) (next : Order Unit) :
    Order Unit :=
  let name := s!"{table pp}/rep{k}"
  let plan := repPlan pp x
  (List.range plan.size).foldr (fun j rest =>
    .round (request (some (p.round k j - 1)) fun held =>
      if j == 0 then pure () else opened pp p (1 + k) (j - 1) plan[j - 1]! (p.round k j - 1) held) fun _ =>
    .round (openingBy src pp p (1 + k) j plan[j]!
      (fun held => expect held (p.round k j) s!"{name}'s round {j} of {plan[j]!} coins" fun b =>
        match roundOf b with
        | some r => r.stream == name && r.n == plan[j]!
        | none => false)
      (roundAfterOf p k j)) fun _ =>
    rest) next

/-- The prover's check before its request after rep `k`'s rounds: the last round's opening. -/
def afterRep (pp : Params) (x : Statement) (p : Places) (k : Nat) (held : Held) : V Unit :=
  let plan := repPlan pp x
  if plan.size == 0 then pure ()
  else opened pp p (1 + k) (plan.size - 1) plan.back! (p.round k plan.size - 1) held

/-- The bytes of the statement's files, in order: the prover's `count` file messages from the place `start`. -/
def filesOf (x : Statement) (start count : Nat) (held : Held) : V (Array ByteArray) := do
  let all := (Array.range count).foldl (fun b i => b ++ held.bytes (start + i)) ByteArray.empty
  let mut at_ := 0
  let mut out := #[]
  for f in x.files do
    let b := all.extract at_ (at_ + f.bytes)
    if b.size != f.bytes || Sha512.hash b != f.sha512 then throw s!"{FILES}{f.name} is not the statement's"
    out := out.push b
    at_ := at_ + f.bytes
  if at_ != all.size then throw s!"{FILES}the files run past the statement's"
  pure out

/-- What the live run read of the setup in the statement, held to the setup's: the link points' `m` and the rep
streams' rounds. -/
def shapeOk (pp : Params) (x : Statement) (mPtsSetup : Nat) (planSetup : Array (String × Nat)) : V Unit := do
  if x.mPts != mPtsSetup then throw s!"{SHAPE}the statement's link points are not the setup's"
  let own := #[0, 1].flatMap fun k => (repPlan pp x).map (s!"{table pp}/rep{k}", ·)
  if own != planSetup then throw s!"{SHAPE}the statement's rep rounds are not the setup's"

def hexF128 (b : ByteArray) : Json := Json.str (hexOf ⟨b.data.reverse⟩)

def f128Hexes (b : ByteArray) : Array Json :=
  (Array.range (b.size / 16)).map fun i => hexF128 (b.extract (16 * i) (16 * i + 16))

def hexDigest (b : ByteArray) : Json := Json.str (hexOf (Sha512.hash b))

def dropFrame (b : ByteArray) : ByteArray := b.extract 5 b.size

/-- A rep stream's round in the record: its `j`, its `n` coins `coins` and the prover's content before them. -/
def roundJson (j n : Nat) (content coins : ByteArray) : Json :=
  Json.mkObj [("coins", Json.arr (f128Hexes (coins.extract 0 (16 * n)))), ("k", Lean.toJson j),
    ("msg", Json.str (hexOf content)), ("msg_len", Lean.toJson content.size), ("msg_sha512", hexDigest content),
    ("n", Lean.toJson n)]

/-- A rep stream in the record, opened at `at_` of `parent` under `label`, bound to `rootB`. -/
def streamJson (o : Open) (rootB : ByteArray) (rounds : Array Json) : Json :=
  Json.mkObj [("at", Lean.toJson o.at_), ("label", Json.str o.label), ("parent", Json.str o.parent),
    ("root_sha512", hexDigest rootB), ("rounds", Json.arr rounds), ("stream", Json.str o.stream)]

/-- **The record's text**, in the form `Flock.Record.decode` reads, of table `t`: the run's `Hello`, its coin tree
where it has one, the prover's `Commit` with its `root_B`, the link points `pts`, the prover's `y`, the rep streams and
the two proofs. -/
def recordText (t : String) (x : Statement) (hello : String) (coinTree : Option Json) (c : Commit)
    (rootB pts y : ByteArray) (streams : Array Json) (proofs : Array ByteArray) : V String := do
  let publics := c.publics.filter (·.1 == t)
  let linked := c.rootF ++ rootB ++ pts ++ y
  -- `sigma` is the prover's `root_F`: Σ depends on the sample, so the statement has none, and `Record.decode` holds
  -- both fields to the setup's (S4, S6)
  canon (Json.mkObj ((coinTree.map ("coin_tree", ·)).toList ++ [
    ("aborted", Json.null),
    ("config", Json.mkObj [("require_link", Json.bool true)]),
    ("hello", Json.str hello),
    ("kind", Json.str "flock-live-session/v1"),
    ("link", Json.mkObj [("mode", Json.str "exchange"), ("points", Json.arr #[Json.arr (f128Hexes (pts.extract 0 (16 * x.mPts))),
        Json.arr (f128Hexes (pts.extract (16 * x.mPts) (32 * x.mPts)))]),
      ("publics", Json.mkObj (publics.toList.map fun (n, b) => (n, Json.str (hexOf b)))),
      ("publics_sha512", Json.mkObj (publics.toList.map fun (n, b) => (n, hexDigest b))),
      ("root_b", Json.mkObj [(t, Json.str (hexOf rootB))]), ("root_b_sha512", Json.mkObj [(t, hexDigest rootB)]),
      ("root_f", Json.str (hexOf c.rootF)), ("root_f_sha512", hexDigest c.rootF), ("sigma", Json.str (hexOf c.rootF)),
      ("y", Json.arr (f128Hexes y))]),
    ("link_mode", Json.str "exchange"),
    ("link_sha512", hexDigest linked),
    ("proof_sha512", Json.arr ((Array.range 2).map fun k =>
      Json.mkObj [("sha512", hexDigest proofs[k]!), ("stream", Json.str s!"{t}/rep{k}")])),
    ("streams", Json.arr streams),
    ("unit_draw", x.sample.getD Json.null)]))

/-- **The record**, built from what the verifier holds, in the form `Flock.Record.decode` reads. -/
def recordBy (src : Source) (pp : Params) (x : Statement) (p : Places) (held : Held) :
    V (String × Array ByteArray) := do
  let ct := coinSpec pp
  let t := table pp
  let some h := helloText (held.bytes p.hello) | throw s!"{REQUEST}the prover's Hello is not a Hello"
  let ν ← nonceOf p held
  let some c := commitOf (held.bytes p.commit) | throw s!"{REQUEST}the prover's Commit is not a Commit"
  let some y := linkBytes (held.bytes p.link) | throw s!"{REQUEST}the prover's Link is not a Link"
  let some rootB := (c.roots.find? (·.1 == t)).map (·.2) | throw s!"{REQUEST}the prover's Commit has no root of {t}"
  let pts := (dropFrame (held.bytes (p.commit + 1))).extract 0 (16 * links x)
  let tr := held.bytes p.tree
  let plan := repPlan pp x
  let streams ← (Array.range 2).mapM fun k => do
    let some o := openOf (held.bytes p.opens[k]!) | throw s!"{REQUEST}the prover's Open of rep {k} is not an Open"
    let rs ← (Array.range plan.size).mapM fun j => do
      let some r := roundOf (held.bytes (p.round k j)) | throw s!"{REQUEST}rep {k} round {j} is not a Round"
      pure (roundJson j r.n r.content (dropFrame (held.bytes (p.round k j + 1))))
    pure (streamJson o rootB rs)
  let proofs ← (Array.range 2).mapM fun k => do
    let some q := proofOf (held.bytes p.proofs[k]!) | throw s!"{REQUEST}the prover's proof of rep {k} is not a Proof"
    pure q.bytes
  let (key, root) ← match src with
    | .own => pure (keyOf (coinSlice p held 0 KEY), rootOf ct tr)
    | .device => do let (_, key, root) ← answered p held; pure (key, root)
  let coinTree := Json.mkObj [("key", Json.str (hexOf key)), ("nonce", Json.str (hexOf ν)),
    ("root", Json.str (hexOf root)), ("spec", ct.toJson)]
  pure (← recordText t x h (some coinTree) c rootB pts y streams proofs, proofs)

def record : Params → Statement → Places → Held → V (String × Array ByteArray) := recordBy .own

/-- What a setup reads of the files `files`, each a name and its bytes (the circuit, the public file, the partition, the
program, then any lookup tables), under the tags `pp.tags`; a refusal starts with `why`. -/
def inputsOf (pp : Params) (files : Array (String × ByteArray)) (why : String := "") : V Witness.Inputs := do
  let partition ← match String.fromUTF8? files[2]!.2 with
    | some s => (JsonParse.parse s).mapError (s!"{why}the partition is not JSON: {·}")
    | none => throw s!"{why}the partition is not UTF-8"
  pure {
    tags := tagsOf pp
    circuitFile := files[0]!.2
    publicFile := files[1]!.2
    count := 1
    tables := files.toList.drop 4
    partition := some partition
    program := some files[3]!.2 }

/-- **The setup and its checks, as `verify` makes them** (`Refusals.setup`), of the inputs `I` under `tags` on the coins
`coins` at the sample `sample`, with no registered reads, known reads, identifier or recursion of the verifier's own.
`zk`: `verify --zk`'s. -/
def setupChecks (zk : Bool) (I : Witness.Inputs) (tags : Tags) (coins : Coins) (sample : Option Json) :
    V (SessionSpec × Array Stmt) :=
  Refusals.setup TemplateQuery.Desc.parse Program.decode zk false (ProvedScope.circuitOf tags I.circuitFile I.tables) tags
    I.circuitFile I.publicFile .empty coins I.tables I.count sample I.partition I.program none none none none none none
    #[] #[] #[] none (pure ()) (fun _ => pure ()) (fun _ => pure ())

/-- **The refusals `verify` makes once its checks pass** (`Refusals.after`), of the statement `sts` the run set up from
`I` under `tags` at the sample `sample`, with the record `text` and no recursion. `coins`: the session's, none where the
run's verifier flipped them. -/
def refusals (zk : Bool) (I : Witness.Inputs) (tags : Tags) (sts : Array Stmt) (sample : Option Json) (text : String)
    (coins : Option Coins) : V Unit :=
  let parsed := ProvedScope.circuitOf tags I.circuitFile I.tables
  let ksParsed := if tags.hiddenOutputs then parsed else HmOut.parse tags I.circuitFile I.tables
  Refusals.after (ProvedScope.checkOf parsed tags zk I.publicFile I.count false false) zk false tags I.tags
    (sts.map fun st => (Setup.ofCircuit st).m) sample (pure ()) I.program parsed ksParsed
    (I.program.map ProvedScope.programDigest) text (if zk then PortRoots.checkOf ksParsed tags I.publicFile else .ok ())
    zk I.publicFile I.count coins

/-- **The last round.** The verifier sets the statement up from the files the prover sent, held to the statement's
digests, with its checks, as `verify --zk` does (`setupChecks`), holds the statement's shape to it,
and accepts when `Flock.Zk.verify` accepts the record it built and the two proofs and `verify --zk` refuses nothing
after it (`refusals`). -/
def checkBy (src : Source) (pp : Params) (x : Statement) (p : Places) (count : Nat) (held : Held) : V Unit := do
  let files ← filesOf x p.files count held
  let I ← inputsOf pp (x.files.zip files |>.map fun (f, b) => (f.name, b)) FILES
  let (text, proofs) ← recordBy src pp x p held
  let tags := Witness.zkTags I
  let sample := if tags.hm96Rows then Witness.recordDraw text else none
  if let some why := ProvedScope.plainLeavesWhy I.tags true then throw why
  if let some why := ProvedScope.wideLeafWhy I.tags true false then throw why
  let (spec, sts) ← setupChecks true I tags (Witness.zkCoins I) sample
  shapeOk pp x spec.mPts (ZkServer.Session.planOf spec sts)
  Zk.verify spec (sts.map Setup.ofCircuit) text proofs
  refusals true I tags sts sample text (some (Witness.zkCoins I))

def check : Params → Statement → Places → Nat → Held → V Unit := checkBy .own

/-- The verifier's own coin tree: it flips the tree's key and every round's coins and salts in its own rounds and builds
the tree, which it sends no one, then `next`. -/
def ownTree (ct : CoinTree.Spec) (p : Places) (next : Order Unit) : Order Unit :=
  (List.range (coinMessages ct)).foldr (fun i rest =>
    .round (.random .verifier [] (flipSize ct i)) fun _ => rest) <|
  .round { sender := .verifier, receivers := [], size := treeBytes ct, compute := fun view => do
      pure (tree ct (← nonceOf p view.held) (coinSlice p view.held 0 (coinBytes ct))) } fun _ =>
  next

/-- **Flock's run.** The prover sends the statement's files. Then each request of its prover's, as `flock-live` frames it,
and the verifier's answer: `Register`, answered with the statement's sample; `Hello`, answered with the coin tree's root
and key (`helloAnswer`), the verifier's own tree (`ownTree`) or its device's; the first rep's `Open`; `Commit`, answered
with the link points' opening; `Link`; each rep's rounds, each answered with its coins' opening (`openingBy`); the second
rep's `Open` between them; the two proofs; `Finish`. The prover checks every answer before its next request. The
verifier's bit is `last` of the places, the files' count of chunks and what it holds, by default `checkBy`. -/
def orderBy (src : Source) (pp : Params) (x : Statement)
    (last : Places → Nat → Held → V Unit := checkBy src pp x) : Order Unit :=
  let ct := coinSpec pp
  let p := placesBy src pp x
  let cs := chunks pp x
  let t := table pp
  let coins : Order Unit → Order Unit := match src with
    | .own => ownTree ct p
    | .device => id
  (List.range cs.size).foldr (fun i rest =>
    .round { sender := .prover, receivers := [.verifier], size := cs[i]!.2, program := some FILE,
             compute := fun _ => pure (be64 cs[i]!.1.toUInt64 ++ be64 cs[i]!.2.toUInt64) } fun _ => rest) <|
  .round (request none) fun _ =>
  .round (answer (sampleFrame x |>.toOption.getD .empty).size fun held => do
    expect held p.register "Register" isRegister
    sampleFrame x) fun _ =>
  .round (request (some (p.register + 1))) fun _ =>
  coins <|
  .round (helloAnswer src pp p) fun _ =>
  .round (request (some p.answer) fun held => do let _ ← answered p held) fun _ =>
  .round (answer OPEN_SIZE fun held => do
    expect held p.opens[0]! s!"the Open of {t}/rep0" fun b => (openOf b).any (·.stream == s!"{t}/rep0")
    pure OK) fun _ =>
  .round (request (some (p.opens[0]! + 1))) fun _ =>
  .round (openingBy src pp p 0 0 (links x) (fun held => expect held p.commit "Commit" fun b => (commitOf b).isSome)
    (linkAfterOf p)) fun _ =>
  .round (request (some (p.commit + 1)) (opened pp p 0 0 (links x) (p.commit + 1))) fun _ =>
  .round (answer OPEN_SIZE fun held => do
    expect held p.link "Link" fun b => (linkBytes b).isSome
    pure OK) fun _ =>
  repRoundsBy src pp x p 0 <|
  .round (request (some (p.opens[1]! - 1)) (afterRep pp x p 0)) fun _ =>
  .round (answer OPEN_SIZE fun held => do
    expect held p.opens[1]! s!"the Open of {t}/rep1" fun b => (openOf b).any (·.stream == s!"{t}/rep1")
    pure OK) fun _ =>
  repRoundsBy src pp x p 1 <|
  .round (request (some (p.proofs[0]! - 1)) (afterRep pp x p 1)) fun _ =>
  .round (answer OPEN_SIZE fun held => do
    expect held p.proofs[0]! s!"the proof of {t}/rep0" fun b => (proofOf b).any fun q => q.table == t && q.rep == 0
    pure OK) fun _ =>
  .round (request (some (p.proofs[1]! - 1))) fun _ =>
  .round (answer OPEN_SIZE fun held => do
    expect held p.proofs[1]! s!"the proof of {t}/rep1" fun b => (proofOf b).any fun q => q.table == t && q.rep == 1
    pure OK) fun _ =>
  .round { (request (some (p.finish - 1))) with size := 1 } fun _ =>
  .last fun view => do
    expect view.held p.finish "Finish" isFinish
    last p cs.size view.held

def order : Params → Statement → Order Unit := orderBy .own

def spec : Spec where
  id := ID
  Params := Params
  Statement := Statement
  Input := Unit
  parties := [.prover, .verifier]
  order := order

/-- Flock's run whose coin tree is the verifier's device's: the challenger samples it under the prover's nonce and opens
each round after what it follows, so the verifier flips no coin of its own. -/
def deviceSpec : Spec where
  id := ID_DEVICE
  Params := Params
  Statement := Statement
  Input := Unit
  parties := [.prover, .verifier]
  order := orderBy .device

def hosted : Hosted where
  spec := spec
  params := decodeParams
  statement := decodeStatement
  input _ := pure ()

def deviceHosted : Hosted where
  spec := deviceSpec
  params := decodeParams
  statement := decodeStatement
  input _ := pure ()

/-- A setup of a run's inputs at a sample. -/
abbrev SetupOf := Witness.Inputs → Option Json → V (SessionSpec × Array Stmt)

/-- The `--zk` setup: what `Witness.setupOf` sets up from the inputs and a record whose `unit_draw` is the sample. -/
def zkSetup : SetupOf := fun I sample => do
  Witness.setupOf I (← canon (Json.mkObj [("unit_draw", sample.getD Json.null)]))

/-- The setup `setup` of the files `files` (`inputsOf`) at the sample `sample`, and its one table. -/
def setupBy (setup : SetupOf) (pp : Params) (files : Array (String × ByteArray)) (sample : Option Json) :
    V (SessionSpec × Stmt) := do
  if files.size < 4 then throw "a statement needs the circuit, the public file, the partition and the program"
  let (spec, sts) ← setup (← inputsOf pp files) sample
  let some st := sts[0]? | throw "the setup has no table"
  pure (spec, st)

/-- The `--zk` setup of the files `files` at the sample `sample` (`setupBy`). -/
def setupAt (pp : Params) (files : Array (String × ByteArray)) (sample : Option Json) : V (SessionSpec × Stmt) :=
  setupBy zkSetup pp files sample

/-- `x` at the shape of the setup `spec`, `st`: its link points' `m` and its rep streams' `m`, `kLog` and claims. -/
def Statement.shaped (x : Statement) (spec : SessionSpec) (st : Stmt) : Statement :=
  { x with mPts := spec.mPts, m := st.m, kLog := st.c.kLog, claims := 2 + spec.points * st.regions.size }

/-- The statement of the files `files` at the sample `sample` under the setup `setup`. -/
def statementBy (setup : SetupOf) (pp : Params) (files : Array (String × ByteArray)) (sample : Option Json) :
    V Statement := do
  let (spec, st) ← setupBy setup pp files sample
  pure (Statement.shaped
    { files := files.map fun (n, b) => ⟨n, b.size, Sha512.hash b⟩, sample, mPts := 0, m := 0, kLog := 0, claims := 0 }
    spec st)

/-- The statement of the files `files` at the sample `sample` under the `--zk` setup (`setupAt`). -/
def statementOf (pp : Params) (files : Array (String × ByteArray)) (sample : Option Json) : V Statement :=
  statementBy zkSetup pp files sample

/-! Each opening of a toy tree opens under its root as the prover checks it, and the named refusals refuse. -/

private def TOY : CoinTree.Spec := ⟨#["session", "t/rep0", "t/rep1"], 2, 3⟩

private def fresh (n : Nat) : ByteArray := ⟨(Array.range n).map fun i => (i * 37 + 11).toUInt8⟩

private def NONCE : ByteArray := ⟨(Array.range 32).map fun i => (200 + i).toUInt8⟩

private def toyOpens : Bool :=
  let coins := fresh (coinBytes TOY)
  let tr := tree TOY NONCE coins
  match ZkServer.Coins.answer (answerOf TOY coins tr).data.toList with
  | .error _ => false
  | .ok (key, root) => (List.range 3).all fun s => (List.range 4).all fun r => (List.range 4).all fun n =>
      match ZkServer.Coins.check TOY NONCE.data.toList key root s r n (openingOf TOY NONCE coins tr s r n).data.toList with
      | .ok c => c.toArray == (coins.extract (roundAt TOY s r) (roundAt TOY s r + 16 * n)).data
      | .error _ => false

#guard toyOpens

#guard
  let coins := fresh (coinBytes TOY)
  let tr := tree TOY NONCE coins
  let o := openingOf TOY NONCE coins tr 1 2 3
  match ZkServer.Coins.answer (answerOf TOY coins tr).data.toList with
  | .ok (key, root) =>
    (ZkServer.Coins.check TOY NONCE.data.toList key root 1 2 3 (o.set! 5 (o.get! 5 ^^^ 1)).data.toList).isOk == false
  | .error _ => false

private def errorOf {α} (v : V α) : String := match v with
  | .ok _ => ""
  | .error e => e

#guard (errorOf (expect #[some ⟨⟨#[6]⟩, 0⟩] 0 "Register" isRegister)).startsWith REQUEST

private def TOY_FILES : Statement :=
  { files := #[⟨"circuit", 2, Sha512.hash ⟨#[1, 2]⟩⟩], sample := none, mPts := 0, m := 0, kLog := 0, claims := 0 }

#guard (filesOf TOY_FILES 0 1 #[some ⟨⟨#[1, 2]⟩, 0⟩]).isOk
#guard (errorOf (filesOf TOY_FILES 0 1 #[some ⟨⟨#[1, 3]⟩, 0⟩])).startsWith FILES

private def TOY_PARAMS : Params := ⟨"verity/flock-circuit", 1⟩

#guard (errorOf (shapeOk TOY_PARAMS TOY_FILES 1 #[])).startsWith SHAPE
#guard (errorOf (shapeOk TOY_PARAMS TOY_FILES 0 #[("circuit/rep0", 1)])).startsWith SHAPE
#guard (sampleFrame TOY_FILES).toOption == some (⟨#[6]⟩ ++ put "null".toUTF8)
#guard (sampleFrame { TOY_FILES with sample := some (Json.mkObj [("law", "subset"), ("k", 1)]) }).toOption ==
  some (⟨#[6]⟩ ++ put "{\"k\":1,\"law\":\"subset\"}".toUTF8)

private def lastOf : Order Unit → Nat → Option (Core.View Unit → V Unit)
  | .last check, _ => some check
  | .round _ next, n + 1 => lastOf (next none) n
  | _, _ => none

/-- The verifier's bit of a run whose last round is the check it is given, here the files' check, at `held`. -/
private def lastAt (held : Held) : V Unit :=
  match lastOf (orderBy .own TOY_PARAMS TOY_FILES fun p count held => do
    let _ ← filesOf TOY_FILES p.files count held) (1 <<< 20) with
  | some check => check { given := (), held, randomness := .empty, now := 0, kept := none }
  | none => throw "no last round"

/-- The files `a`, `b` at the toy run's first places and its `Finish` at its own. -/
private def toyHeld (a b : UInt8) : Held :=
  let at_ := (placesBy .own TOY_PARAMS TOY_FILES).finish
  ((Array.replicate (at_ + 1) none).set! 0 (some ⟨⟨#[a]⟩, 0⟩) |>.set! 1 (some ⟨⟨#[b]⟩, 0⟩)).set! at_ (some ⟨⟨#[6]⟩, 0⟩)

-- the run's last round is the check it is given: it accepts the files and refuses a changed byte by the check's name
#guard (lastAt (toyHeld 1 2)).isOk
#guard (errorOf (lastAt (toyHeld 1 3))).startsWith FILES

end VStar.FlockRun
