/-
One plain run of Flock, the argument system, as a spec: the prover's messages are its requests' rows, each of the length
the statement's shape gives, and its proofs; every message of the verifier's before its last round is coins, which it
flips after the prover's messages and sends as they are, or which its device's coin tree opens (`Source`); and the last
round builds the requests from their rows and the shape (`FlockPlainFrames`) and is `Flock.verify` on the record the
verifier builds from them.
-/
module

public import CoreProtocol.RecExample
public import Flock.RecVStar
public import Spot.ChallengerInnerTrees
public import VStarRecursive.FlockRun
public import VStarRecursive.FlockPlainFrames
meta import CoreProtocol.RecExample
meta import Flock.RecVStar
meta import Spot.ChallengerInnerTrees
meta import VStarRecursive.FlockRun
meta import VStarRecursive.FlockPlainFrames

@[expose] public section

namespace VStar.FlockPlainRun

open Lean (Json)
open Flock
open Core (Party Held Message Order Spec Hosted)
open FlockRun (Statement FLIP links)

def ID : String := "verity/flock-plain-run/v1"

def ID_DEVICE : String := "verity/flock-plain-run/device/v1"

/-- Where the run's coins come from. -/
inductive Source where
  /-- The verifier flips each request's coins after it and sends them as they are. -/
  | fresh
  /-- The verifier's device, the challenger: it samples the coin tree under the nonce the verifier flips
  (`FlockRun.TREE`) and opens each request's coins after the challenger's record of the request, as `rec_live`'s
  live-coin part does (`FlockRun.OPEN`). -/
  | device
  deriving BEq, Inhabited

/-- The coin tree of the device's run: a recursive run's inner statement's (`RecVStar.innerCoinSpec`). -/
def treeSpec : CoinTree.Spec := RecVStar.innerCoinSpec

/-- The bytes of the nonce the verifier flips for the device's coin tree. -/
def NONCE : Nat := 32

/-- The bytes of the device's answer to `FlockRun.TREE`: the tree's root and key (`FlockRun.answerOf`'s form). -/
def ANSWER : Nat := 325

/-- The prover's device's function for its rows. It is handed (`Core.Protocol.frame`) the answers to write, each
followed by reading the prover's next request (`Register` it answers with the sample's frame it is handed, and `Hello`,
`Open` and `Ping` with `Ok`), the frame that answers `Register`, the row's index (`be64`), and how it cuts the last
request into rows: whether it is its rep's first round (`be64`) and its copies of `root_B` (`be64`). It gives that row:
`root_B`'s nodes' of a `Commit`, a `Round`'s free elements' and fresh tops' (`FlockPlainFrames.roundRows`), and a
proof's whole frame. -/
def ROW : String := "row"

/-! Refusals by name. -/

/-- The prover's message is not the frame the order has at its place. -/
def MESSAGE : String := "FLOCK-PLAIN-RUN-MESSAGE: "

/-- The statement's shape is not the plain setup's. -/
def SHAPE : String := "FLOCK-PLAIN-RUN-SHAPE: "

structure Params extends FlockRun.Params where
  /-- The most bytes of a proof's message. -/
  proof : Nat
  deriving Inhabited

def decodeParams (j : Json) : V Params := do
  pure { toParams := ← FlockRun.decodeParams j, proof := ← J.nat j "proof" "params" }

/-- The coins a run's setup names: fresh coins, or the device's coin tree. -/
def coinsOf : Source → Coins
  | .fresh => .fresh
  | .device => .tree treeSpec

/-- The plain setup on the coins of `src`: the tags' statement at the sample. -/
def setupBy (src : Source) : FlockRun.SetupOf := fun I sample =>
  Flock.Stmt.setupTables I.tags I.circuitFile I.publicFile (coinsOf src) I.count I.tables (sample.map Flock.norm)
    I.partition I.program

/-- The plain setup: the tags' statement on fresh coins, at the sample. -/
def plainSetup : FlockRun.SetupOf := setupBy .fresh

/-- The statement of the files `files` at the sample `sample` under the plain setup. -/
def statementOf (pp : FlockRun.Params) (files : Array (String × ByteArray)) (sample : Option Json) : V Statement :=
  FlockRun.statementBy plainSetup pp files sample

/-- **Each rep's rounds' coin counts**, a function of the statement's shape: one fast100 rep's rounds
(`RecVStar.repRounds`) but those of no coins, which squeeze nothing (`Transcript.squeeze`). The last round holds them to
`Flock.verify`'s replay, which refuses a record whose rounds it does not consume. -/
def plan (x : Statement) : Array Nat :=
  ((RecVStar.repRounds x.m x.kLog x.claims).map fun rs => (rs.map (·.1)).filter (· != 0)).getD #[]

/-- The verifier's messages that carry `bytes` coins, each at most `FLIP` bytes. -/
def pieces (bytes : Nat) : Nat := (bytes + FLIP - 1) / FLIP

/-- One of the prover's requests as the order carries it: its messages' sizes, each exact but a proof's, the bytes of
coins the verifier flips after it, and how the device cuts it into rows (`ROW`). -/
structure Slot where
  sizes : List Nat
  exact : Bool := true
  coins : Nat := 0
  first : Bool := false
  copies : Nat := 0
  deriving Inhabited

/-- Each rep's rounds' count. -/
def reps (x : Statement) : Nat := (FlockPlainFrames.roundsAt x.m x.kLog x.claims).size

/-- **The prover's requests**, a function of the statement's shape: the `Commit`, `root_B`'s rows, after which the
verifier flips the link points; the `Link`, of none; each rep's rounds, each its rows (`FlockPlainFrames.rowSizes`) and
then its coins; the two proofs. -/
def slots (pp : Params) (x : Statement) : Array Slot :=
  let plan := plan x
  let rep := (FlockPlainFrames.roundsAt x.m x.kLog x.claims).mapIdx fun j r =>
    { sizes := FlockPlainFrames.rowSizes r, coins := 16 * plan.getD j 0, first := j == 0,
      copies := FlockPlainFrames.copiesOf r : Slot }
  let proof : Slot := { sizes := [pp.proof], exact := false }
  #[{ sizes := List.replicate (FlockPlainFrames.rootNodes x.m) FlockPlainFrames.ROW_BYTES, coins := 16 * links x },
    { sizes := [] }] ++ rep ++ rep ++ #[proof, proof]

structure Places where
  /-- Each request's first message. -/
  rows : Array Nat
  /-- Each request's coins' first message. -/
  coins : Array Nat
  last : Nat
  /-- The nonce the verifier flips for its device's coin tree, and the tree's root and key: the device's run's. -/
  nonce : Nat := 0
  answer : Nat := 0

/-- The verifier's messages that carry a request's `bytes` coins: the pieces it flips, or the device's one opening. -/
def coinMessages (src : Source) (bytes : Nat) : Nat :=
  match src with
  | .fresh => pieces bytes
  | .device => if bytes == 0 then 0 else 1

/-- The places of the order's messages (`orderBy src`): with the device's coin tree, the nonce and the tree's answer
follow the files. -/
def placesBy (src : Source) (pp : Params) (x : Statement) : Places := Id.run do
  let files := (FlockRun.chunks pp.toParams x).size
  let mut at_ := if src == .device then files + 2 else files
  let mut rows := #[]
  let mut coins := #[]
  for s in slots pp x do
    rows := rows.push at_
    at_ := at_ + s.sizes.length
    coins := coins.push at_
    at_ := at_ + coinMessages src s.coins
  return { rows, coins, last := at_, nonce := files, answer := files + 1 }

/-- The places of the order's messages (`order`). -/
def places : Params → Statement → Places := placesBy .fresh

/-- The coins the verifier flipped, `bytes` of them, in its messages from the place `start`. -/
def coinsAt (held : Held) (start bytes : Nat) : ByteArray :=
  (Array.range (pieces bytes)).foldl (fun b i => b ++ held.bytes (start + i)) .empty

/-- The coin tree's stream and round of request `i`'s coins: the link points the tree's `session` round 0, and rep
`k`'s round `j` its stream's round `j`. -/
def treeAt (x : Statement) (i : Nat) : Nat × Nat :=
  if i < 2 then (0, 0) else (1 + (i - 2) / reps x, (i - 2) % reps x)

/-- The device's nonce, and the tree's key and root its answer names (`ZkServer.Coins.answer`). -/
def treeOf (p : Places) (held : Held) : V (ByteArray × ByteArray × ByteArray) := do
  match ZkServer.Coins.answer (held.bytes p.answer).data.toList with
  | .ok (key, root) => pure (held.bytes p.nonce, key, ⟨root.toArray⟩)
  | .error e => throw e

/-- **Request `i`'s coins**: those the verifier flipped after it, or those the device's opening after it opens under
the tree (`ZkServer.Coins.check`), a refusal by name where it does not. -/
def coinsBy (src : Source) (sl : Array Slot) (x : Statement) (p : Places) (i : Nat) (held : Held)
    (ct : CoinTree.Spec := treeSpec) : V ByteArray :=
  match src with
  | .fresh => pure (coinsAt held p.coins[i]! sl[i]!.coins)
  | .device => do
    let (ν, key, root) ← treeOf p held
    let (s, r) := treeAt x i
    match ZkServer.Coins.check ct ν.data.toList key root.data.toList s r (sl[i]!.coins / 16)
        (held.bytes p.coins[i]!).data.toList with
    | .ok c => pure ⟨c.toArray⟩
    | .error e => throw s!"{ZkServer.Coins.STOP}{e}"

/-- A round's rows as the challenger records them: the commit strings of its fresh tops' rows, a top's nodes a
list, and of its free elements' row, where it has free elements. -/
def entryRows (round : Array FlockPlainFrames.Item) (rows : List ByteArray) : List (List ByteArray) × List ByteArray :=
  let (free, tops) := if FlockPlainFrames.elementsOf round == 0 then ([], rows) else (rows.take 1, rows.drop 1)
  let (grouped, _) := (FlockPlainFrames.topsOf round).foldl (fun (out, rest) n => (out ++ [rest.take n], rest.drop n))
    (([] : List (List ByteArray)), tops)
  (grouped, free)

/-- **The challenger's record of rep `k`'s round `j`** without its coins (`rec_live.LiveCoinPart.round`'s entry), its
rows `rows` as the verifier holds them: under recursion their commitments. -/
def entryOf (x : Statement) (t : String) (k j : Nat) (rows : List ByteArray) : Json :=
  let round := (FlockPlainFrames.roundsAt x.m x.kLog x.claims)[j]!
  let (tops, free) := entryRows round rows
  let hexes := fun (l : List ByteArray) => Json.arr (l.map fun b => Json.str (hexOf b)).toArray
  Json.mkObj [("stream", Json.str s!"{t}/rep{k}"), ("k", Lean.toJson j), ("tops", Json.arr (tops.map hexes).toArray),
    ("level0", Lean.toJson (FlockPlainFrames.copiesOf round)), ("commits", hexes free),
    ("n", Lean.toJson (FlockPlainFrames.coinsOf round))]

/-- The challenger's record of `Commit`'s level-0 top (`link.roots`), its rows `rows` as the verifier holds them. -/
def rootsOf (t : String) (rows : List ByteArray) : Json :=
  Json.mkObj [(t, Json.arr (rows.map fun b => Json.str (hexOf b)).toArray)]

/-- What the device opens request `i`'s coins after: `rec_live.link_after` of the challenger's record of `Commit`'s top,
or `rec_live.round_after` of its record of the round. -/
def afterOf (pp : Params) (x : Statement) (sl : Array Slot) (p : Places) (i : Nat) (held : Held) : V ByteArray :=
  let rows := (List.range (sl[i]!.sizes.length)).map fun k => held.bytes (p.rows[i]! + k)
  let t := FlockRun.table pp.toParams
  if i < 2 then Spot.Challenger.linkAfterRoots (rootsOf t rows)
  else Spot.Challenger.roundAfter (entryOf x t ((i - 2) / reps x) ((i - 2) % reps x) rows)

/-- What the verifier hands its device for request `i`'s coins (`FlockRun.OPEN`). -/
def openAsked (pp : Params) (x : Statement) (sl : Array Slot) (p : Places) (i : Nat) (held : Held) : V ByteArray := do
  let (_, _, root) ← treeOf p held
  let (s, r) := treeAt x i
  pure (← canon (Json.mkObj [("after", Json.str (hexOf (← afterOf pp x sl p i held))),
    ("n", Lean.toJson (sl[i]!.coins / 16)), ("round", Lean.toJson r), ("stream", Json.str (treeSpec.streams[s]?.getD "")),
    ("tree", Json.str (hexOf root))])).toUTF8

/-- What the verifier hands its device for the tree (`FlockRun.TREE`): its nonce and the tree's spec. -/
def treeAsked (p : Places) (held : Held) : V ByteArray := do
  pure (← canon (Json.mkObj [("nonce", Json.str (hexOf (held.bytes p.nonce))), ("spec", treeSpec.toJson)])).toUTF8

/-- The verifier flips `bytes` coins and sends them to the prover as they are, at most `FLIP` bytes a message. -/
def flips (bytes : Nat) (next : Order Unit) : Order Unit :=
  (List.range (pieces bytes)).foldr (fun i rest =>
    .round (.random .verifier [.prover] (min FLIP (bytes - i * FLIP))) fun _ => rest) next

/-- What the prover's device writes before the prover's request `i`: nothing before the first, the coins of the
request before (`coinsBy`) as `Resp::Coins`, or `Ok` to one after which the verifier sends none. -/
def answer (src : Source) (x : Statement) (sl : Array Slot) (p : Places) (i : Nat) (held : Held) : V ByteArray :=
  if i == 0 then pure .empty
  else if sl[i - 1]!.coins > 0 then do pure (FlockRun.coinsFrame (← coinsBy src sl x p (i - 1) held))
  else pure FlockRun.OK

/-- The requests whose answers request `i`'s first message carries: `i` and the requests of no rows just before it. -/
def pending (sl : Array Slot) (i : Nat) : List Nat :=
  ((List.range i).reverse.takeWhile fun h => sl[h]!.sizes.isEmpty).reverse ++ [i]

/-- Row `k` of the prover's request `i`, a message to the verifier: its device's `ROW`. -/
def message (src : Source) (x : Statement) (sl : Array Slot) (p : Places) (i k : Nat) : Message Unit :=
  let s := sl[i]!
  { sender := .prover, receivers := [.verifier], size := s.sizes.getD k 0, exact := s.exact, program := some ROW,
    compute := fun view => do
      let answers ← if k == 0 then (pending sl i).toArray.mapM fun h => answer src x sl p h view.held else pure #[]
      pure (Core.Protocol.frame #[Core.Protocol.frame answers, ← FlockRun.sampleFrame x, be64 k.toUInt64,
        be64 (if s.first then 1 else 0), be64 s.copies.toUInt64]) }

/-- The prover's request at `i`, read as `what` by `parse`. -/
def read {α} (reqs : Array ByteArray) (i : Nat) (what : String) (parse : ByteArray → Option α) : V α :=
  match parse (reqs.getD i .empty) with
  | some a => pure a
  | none => throw s!"{MESSAGE}the prover's request {i} is not {what}"

/-- The shape of the run's rounds (`FlockPlainFrames.Shape`) at the statement `x`, its setup `spec`, `st`, and
`root_B`. -/
def shapeOf (pp : Params) (x : Statement) (spec : SessionSpec) (st : Flock.Stmt) (rootB : ByteArray) :
    FlockPlainFrames.Shape :=
  let t := FlockRun.table pp.toParams
  { table := t, domain := spec.domain t, digest := (Setup.ofCircuit st).digest, rootB, m := x.m, kLog := x.kLog,
    claims := x.claims }

/-- **The prover's requests from what the verifier holds**: the `Commit` from `root_B`'s rows and the setup's Σ, the
`Link`, each rep's rounds from their rows and the shape (`FlockPlainFrames`), and the two proofs. -/
def requests (pp : Params) (x : Statement) (p : Places) (spec : SessionSpec) (st : Flock.Stmt) (held : Held) :
    V (Array ByteArray) := do
  let sl := slots pp x
  let rows (i : Nat) : List ByteArray := (List.range (sl[i]!.sizes.length)).map fun k => held.bytes (p.rows[i]! + k)
  let n := reps x
  let sh := shapeOf pp x spec st (FlockPlainFrames.rootOf (rows 0))
  let rounds ← (Array.range (2 * n)).mapM fun i => FlockPlainFrames.roundFrame sh (i / n) (i % n) (rows (2 + i))
  pure (#[FlockPlainFrames.commitFrame spec.sigma (FlockRun.table pp.toParams) (rows 0), FlockPlainFrames.linkFrame] ++
    rounds ++ #[held.bytes p.rows[2 + 2 * n]!, held.bytes p.rows[3 + 2 * n]!])

/-- The device's run's `Hello` and coin tree as its record holds them: the setup's `Hello` with the nonce the verifier
flipped in its `coins` (`CoinTree.Spec.coins`), and the tree's key, nonce, root and spec. -/
def treeRecord (spec : SessionSpec) (p : Places) (held : Held) (ct : CoinTree.Spec := treeSpec) :
    V (String × Json) := do
  let (ν, key, root) ← treeOf p held
  let hello ← (JsonParse.parse spec.hello).mapError (s!"the setup's Hello is not JSON: " ++ ·)
  pure (← canon (hello.setObjVal! "coins" (ct.coins (hexOf ν))),
    Json.mkObj [("key", Json.str (hexOf key)), ("nonce", Json.str (hexOf ν)), ("root", Json.str (hexOf root)),
      ("spec", ct.toJson)])

/-- **The record**, built from the prover's requests `reqs` and the run's coins (`coinsBy`), in the form
`Flock.Record.decode` reads: the setup's `Hello`, and on the device's coin tree its nonce and the tree (`treeRecord`),
the coins as the link points and as each round's coins, and the requests. -/
def record (src : Source) (pp : Params) (x : Statement) (p : Places) (spec : SessionSpec) (reqs : Array ByteArray)
    (held : Held) : V (String × Array ByteArray) := do
  let t := FlockRun.table pp.toParams
  let sl := slots pp x
  let c ← read reqs 0 "a Commit" FlockRun.commitOf
  let y ← read reqs 1 "a Link" FlockRun.linkBytes
  let some rootB := (c.roots.find? (·.1 == t)).map (·.2) | throw s!"{MESSAGE}the prover's Commit has no root of {t}"
  let plan := plan x
  let n := reps x
  let streams ← (Array.range 2).mapM fun k => do
    let rs ← (Array.range n).mapM fun j => do
      let i := 2 + k * n + j
      let r ← read reqs i s!"rep {k}'s round {j}" FlockRun.roundOf
      pure (FlockRun.roundJson j plan[j]! r.content (← coinsBy src sl x p i held))
    pure (FlockRun.streamJson ⟨s!"{t}/rep{k}", "", spec.domain t k, 0⟩ rootB rs)
  let proofs ← (Array.range 2).mapM fun k => do
    pure (← read reqs (2 + 2 * n + k) s!"the proof of rep {k}" FlockRun.proofOf).bytes
  let (hello, coinTree) ← match src with
    | .fresh => pure (spec.hello, none)
    | .device => do let (h, ct) ← treeRecord spec p held; pure (h, some ct)
  pure (← FlockRun.recordText t x hello coinTree c rootB (← coinsBy src sl x p 0 held) y streams proofs, proofs)

/-- The statement's shape is the setup's (`Statement.shaped`): the plan its rounds follow is the plain setup's. -/
def shapeOk (x : Statement) (spec : SessionSpec) (st : Flock.Stmt) : V Unit :=
  let own := x.shaped spec st
  if (x.mPts, x.m, x.kLog, x.claims) == (own.mPts, own.m, own.kLog, own.claims) then pure ()
  else throw s!"{SHAPE}the statement's link points or rep rounds are not the plain setup's"

/-- **The last round.** The verifier sets the statement up from the files the prover sent, held to the statement's
digests, on the coins of `src` (`coinsOf`), with `verify`'s checks (`FlockRun.setupChecks`), holds the statement's shape
to it, builds the prover's requests from their rows (`requests`), and accepts when `Flock.verify` accepts the record it
built and the two proofs and `verify` refuses nothing after it (`FlockRun.refusals`): on fresh coins nothing but a record
file's coins, which the verifier flipped here, and on the device's tree nothing at all. -/
def check (src : Source) (pp : Params) (x : Statement) (p : Places) (count : Nat) (held : Held) : V Unit := do
  let files ← FlockRun.filesOf x 0 count held
  let I ← FlockRun.inputsOf pp.toParams (x.files.zip files |>.map fun (f, b) => (f.name, b)) FlockRun.FILES
  if let some why := ProvedScope.wideLeafWhy I.tags false false then throw why
  let (spec, sts) ← FlockRun.setupChecks false I I.tags (coinsOf src) (x.sample.map Flock.norm)
  let some st := sts[0]? | throw "the setup has no table"
  shapeOk x spec st
  let reqs ← requests pp x p spec st held
  let (text, proofs) ← record src pp x p spec reqs held
  let sample := if I.tags.hm96Rows then Witness.recordDraw text else none
  Flock.verify spec (sts.map Flock.Setup.ofCircuit) text proofs
  FlockRun.refusals false I I.tags sts sample text (if src == .device then some (coinsOf src) else none)

/-- **The prover's requests from their rows**, at the statement `x` of the files `files`: the `Commit`, the `Link` and
each rep's rounds in `reqs`, each cut into its rows and built back (`FlockPlainFrames`), and the places of those that
are not the request they were cut from. -/
def rebuilt (pp : Params) (x : Statement) (files : Array (String × ByteArray)) (reqs : Array ByteArray) :
    V (Nat × Array Nat) := do
  let I ← FlockRun.inputsOf pp.toParams files FlockRun.FILES
  let (spec, sts) ← FlockRun.setupChecks false I I.tags .fresh (x.sample.map Flock.norm)
  let some st := sts[0]? | throw "the setup has no table"
  let t := FlockRun.table pp.toParams
  let some commit := reqs[0]? | throw "no Commit"
  let rows ← FlockPlainFrames.commitRows commit t
  let sh := shapeOf pp x spec st (FlockPlainFrames.rootOf rows)
  let n := (FlockPlainFrames.rounds sh).size
  let mut bad := #[]
  if FlockPlainFrames.commitFrame spec.sigma t rows != commit then bad := bad.push 0
  if reqs[1]? != some FlockPlainFrames.linkFrame then bad := bad.push 1
  for k in [0:2] do
    for j in [0:n] do
      let i := 2 + k * n + j
      let f := reqs[i]?.getD .empty
      match FlockPlainFrames.roundRows sh k j f with
      | .ok rows => if (FlockPlainFrames.roundFrame sh k j rows).toOption != some f then bad := bad.push i
      | .error _ => bad := bad.push i
  pure (2 + 2 * n, bad)

/-- The verifier's messages after request `i`, then `next`: the coins it flips, or the device's opening of them after
the challenger's record of the request (`openAsked`). -/
def coinRounds (src : Source) (pp : Params) (x : Statement) (sl : Array Slot) (p : Places) (i : Nat)
    (next : Order Unit) : Order Unit :=
  match src with
  | .fresh => flips sl[i]!.coins next
  | .device =>
    if sl[i]!.coins == 0 then next
    else
      .round { sender := .verifier, receivers := [.prover],
               size := FlockRun.openingSize treeSpec (sl[i]!.coins / 16), program := some FlockRun.OPEN,
               compute := fun view => openAsked pp x sl p i view.held } fun _ => next

/-- **Flock's plain run.** The prover sends the statement's files; on the device's coin tree the verifier flips its
nonce and sends it and the tree's root and key (`FlockRun.TREE`); then the prover sends each of its requests (`slots`)
as its rows, each one message of the length the shape gives, after which the verifier sends the request's coins
(`coinRounds`). The verifier checks nothing before its last round, `check`. -/
def orderBy (src : Source) (pp : Params) (x : Statement) : Order Unit :=
  let sl := slots pp x
  let p := placesBy src pp x
  let cs := FlockRun.chunks pp.toParams x
  let tree : Order Unit → Order Unit := match src with
    | .fresh => id
    | .device => fun next =>
      .round (.random .verifier [.prover] NONCE) fun _ =>
      .round { sender := .verifier, receivers := [.prover], size := ANSWER, program := some FlockRun.TREE,
               compute := fun view => treeAsked p view.held } fun _ => next
  (List.range cs.size).foldr (fun i rest =>
    .round { sender := .prover, receivers := [.verifier], size := cs[i]!.2, program := some FlockRun.FILE,
             compute := fun _ => pure (be64 cs[i]!.1.toUInt64 ++ be64 cs[i]!.2.toUInt64) } fun _ => rest) <|
  tree <|
  (List.range sl.size).foldr (fun i rest =>
    (List.range (sl[i]!.sizes.length)).foldr (fun k rest => .round (message src x sl p i k) fun _ => rest)
      (coinRounds src pp x sl p i rest)) <|
  .last fun view => check src pp x p cs.size view.held

def order : Params → Statement → Order Unit := orderBy .fresh

def spec : Spec where
  id := ID
  Params := Params
  Statement := Statement
  Input := Unit
  parties := [.prover, .verifier]
  order := order

/-- Flock's plain run whose coins are the verifier's device's tree. -/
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
  statement := FlockRun.decodeStatement
  input _ := pure ()

def deviceHosted : Hosted where
  spec := deviceSpec
  params := decodeParams
  statement := FlockRun.decodeStatement
  input _ := pure ()

/-- The plain run under recursion with `main`'s row commitment (`FlockPlainFrames.rowCom`) and the toy outer argument
system. -/
def recSpec : Spec := Core.Rec.spec spec FlockPlainFrames.rowCom Core.SpecExample.shown (fun _ _ claim => claim) id

def hostedRec : Hosted :=
  Core.Rec.hosted hosted FlockPlainFrames.rowCom Core.SpecExample.shown (fun j => Flock.J.asNat j "shown")
    (fun _ _ claim => claim) id

/-! The order's places, the verifier's messages, and the named refusals. -/

private def TOY_PARAMS : Params := { tags := "verity/flock-circuit", chunk := 4, proof := 128 }

private def TOY : Statement :=
  { files := #["circuit", "public", "partition", "program"].map (⟨·, 3, .empty⟩), sample := none, mPts := 20, m := 22,
    kLog := 12, claims := 6 }

/-- The senders and receivers of the order's first `most` rounds, each prover's message answered as one byte of
zeros. -/
private def rounds : Nat → Order Unit → List (Party × List Party)
  | most + 1, .round m next => (m.sender, m.receivers) :: rounds most (next (some ⟨#[0]⟩))
  | most + 1, .run _ _ _ _ next => rounds most next
  | _, _ => []

private def ROUNDS : List (Party × List Party) := rounds (1 <<< 16) (order TOY_PARAMS TOY)

#guard spec.id == ID && spec.parties == [.prover, .verifier]
#guard recSpec.id == s!"rec({ID},hm96-sha512/row/v1,example/shown)" && recSpec.parties == [.prover, .verifier]
#guard (plan TOY).size > 0 && (plan TOY).all (· != 0) && reps TOY == (plan TOY).size
-- every message of the verifier's before its last round is coins it sends the prover
#guard ROUNDS.all fun (s, r) => s == .prover && r == [.verifier] || s == .verifier && r == [.prover]
#guard ROUNDS.length == (places TOY_PARAMS TOY).last
#guard (places TOY_PARAMS TOY).rows.size == 4 + 2 * reps TOY
-- the files' three chunks, then each request's rows
#guard (ROUNDS.filter (·.1 == .prover)).length == 3 + ((slots TOY_PARAMS TOY).toList.map (·.sizes.length)).sum
-- every row is exact, and only the proofs are not
#guard (slots TOY_PARAMS TOY).toList.zipIdx.all fun (s, i) => s.exact == (i < 2 + 2 * reps TOY)
#guard ROUNDS[(places TOY_PARAMS TOY).rows[3 + 2 * reps TOY]!]? == some (.prover, [.verifier])
-- the rows' answers: each request's but the first is written once, before the request after it
#guard ((List.range (slots TOY_PARAMS TOY).size).filter (fun i => !(slots TOY_PARAMS TOY)[i]!.sizes.isEmpty)
  |>.flatMap (pending (slots TOY_PARAMS TOY))) == List.range (slots TOY_PARAMS TOY).size

private def DEVICE_ROUNDS : List (Party × List Party) := rounds (1 <<< 16) (orderBy .device TOY_PARAMS TOY)

#guard deviceSpec.id == ID_DEVICE && deviceSpec.parties == [.prover, .verifier]
#guard DEVICE_ROUNDS.length == (placesBy .device TOY_PARAMS TOY).last
#guard DEVICE_ROUNDS.all fun (s, r) => s == .prover && r == [.verifier] || s == .verifier && r == [.prover]
-- the nonce and the tree's answer, then one opening for each request the verifier sends coins after
#guard (DEVICE_ROUNDS.filter (·.1 == .verifier)).length == 2 + ((slots TOY_PARAMS TOY).toList.filter (·.coins > 0)).length
#guard DEVICE_ROUNDS[(placesBy .device TOY_PARAMS TOY).nonce]? == some (.verifier, [.prover])

private def errorOf {α} (v : V α) : String := match v with
  | .ok _ => ""
  | .error e => e

#guard (errorOf (read #[⟨#[6]⟩] 0 "a Commit" FlockRun.commitOf)).startsWith MESSAGE
#guard (errorOf (shapeOk TOY default default)).startsWith SHAPE


end VStar.FlockPlainRun
