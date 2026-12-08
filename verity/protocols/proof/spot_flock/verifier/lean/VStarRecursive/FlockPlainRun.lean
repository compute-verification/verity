/-
One plain run of Flock, the argument system, as a spec: the prover's messages are its requests' rows, each of the length
the statement's shape gives, and its proofs; every message of the verifier's before its last round is coins it flips
after the prover's messages and sends as they are; and the last round builds the requests from their rows and the shape
(`FlockPlainFrames`) and is `Flock.verify` on the record the verifier builds from them.
-/
module

public import CoreProtocol.RecExample
public import Flock.RecVStar
public import VStarRecursive.FlockRun
public import VStarRecursive.FlockPlainFrames
meta import CoreProtocol.RecExample
meta import Flock.RecVStar
meta import VStarRecursive.FlockRun
meta import VStarRecursive.FlockPlainFrames

@[expose] public section

namespace VStar.FlockPlainRun

open Lean (Json)
open Flock
open Core (Party Held Message Order Spec Hosted)
open FlockRun (Statement FLIP links)

def ID : String := "verity/flock-plain-run/v1"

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

/-- The plain setup: the tags' statement on fresh coins, at the sample. -/
def plainSetup : FlockRun.SetupOf := fun I sample =>
  Flock.Stmt.setupTables I.tags I.circuitFile I.publicFile .fresh I.count I.tables (sample.map Flock.norm) I.partition I.program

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

/-- The places of the order's messages (`order`). -/
def places (pp : Params) (x : Statement) : Places := Id.run do
  let mut at_ := (FlockRun.chunks pp.toParams x).size
  let mut rows := #[]
  let mut coins := #[]
  for s in slots pp x do
    rows := rows.push at_
    at_ := at_ + s.sizes.length
    coins := coins.push at_
    at_ := at_ + pieces s.coins
  return { rows, coins, last := at_ }

/-- The coins the verifier flipped, `bytes` of them, in its messages from the place `start`. -/
def coinsAt (held : Held) (start bytes : Nat) : ByteArray :=
  (Array.range (pieces bytes)).foldl (fun b i => b ++ held.bytes (start + i)) .empty

/-- The verifier flips `bytes` coins and sends them to the prover as they are, at most `FLIP` bytes a message. -/
def flips (bytes : Nat) (next : Order Unit) : Order Unit :=
  (List.range (pieces bytes)).foldr (fun i rest =>
    .round (.random .verifier [.prover] (min FLIP (bytes - i * FLIP))) fun _ => rest) next

/-- What the prover's device writes before the prover's next request: the coins of the verifier's messages from
`start`, `bytes` of them, as `Resp::Coins`. -/
def coinsAnswer (start bytes : Nat) (held : Held) : ByteArray := FlockRun.coinsFrame (coinsAt held start bytes)

/-- What the prover's device writes before the prover's request `i`: nothing before the first, the coins the verifier
flipped after the request before, or `Ok` to one after which it flips none. -/
def answer (sl : Array Slot) (p : Places) (i : Nat) : Held → ByteArray :=
  if i == 0 then fun _ => .empty
  else if sl[i - 1]!.coins > 0 then coinsAnswer p.coins[i - 1]! sl[i - 1]!.coins
  else fun _ => FlockRun.OK

/-- The requests whose answers request `i`'s first message carries: `i` and the requests of no rows just before it. -/
def pending (sl : Array Slot) (i : Nat) : List Nat :=
  ((List.range i).reverse.takeWhile fun h => sl[h]!.sizes.isEmpty).reverse ++ [i]

/-- Row `k` of the prover's request `i`, a message to the verifier: its device's `ROW`. -/
def message (x : Statement) (sl : Array Slot) (p : Places) (i k : Nat) : Message Unit :=
  let s := sl[i]!
  { sender := .prover, receivers := [.verifier], size := s.sizes.getD k 0, exact := s.exact, program := some ROW,
    compute := fun view => do
      let answers := if k == 0 then (pending sl i).toArray.map fun h => answer sl p h view.held else #[]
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

/-- **The record**, built from the prover's requests `reqs` and the verifier's coins, in the form `Flock.Record.decode`
reads: the setup's `Hello`, no coin tree, its own coins as the link points and as each round's coins, and the requests. -/
def record (pp : Params) (x : Statement) (p : Places) (spec : SessionSpec) (reqs : Array ByteArray) (held : Held) :
    V (String × Array ByteArray) := do
  let t := FlockRun.table pp.toParams
  let c ← read reqs 0 "a Commit" FlockRun.commitOf
  let y ← read reqs 1 "a Link" FlockRun.linkBytes
  let some rootB := (c.roots.find? (·.1 == t)).map (·.2) | throw s!"{MESSAGE}the prover's Commit has no root of {t}"
  let plan := plan x
  let n := reps x
  let streams ← (Array.range 2).mapM fun k => do
    let rs ← (Array.range n).mapM fun j => do
      let i := 2 + k * n + j
      let r ← read reqs i s!"rep {k}'s round {j}" FlockRun.roundOf
      pure (FlockRun.roundJson j plan[j]! r.content (coinsAt held p.coins[i]! (16 * plan[j]!)))
    pure (FlockRun.streamJson ⟨s!"{t}/rep{k}", "", spec.domain t k, 0⟩ rootB rs)
  let proofs ← (Array.range 2).mapM fun k => do
    pure (← read reqs (2 + 2 * n + k) s!"the proof of rep {k}" FlockRun.proofOf).bytes
  pure (← FlockRun.recordText t x spec.hello none c rootB (coinsAt held p.coins[0]! (16 * links x)) y streams proofs, proofs)

/-- The statement's shape is the setup's (`Statement.shaped`): the plan its rounds follow is the plain setup's. -/
def shapeOk (x : Statement) (spec : SessionSpec) (st : Flock.Stmt) : V Unit :=
  let own := x.shaped spec st
  if (x.mPts, x.m, x.kLog, x.claims) == (own.mPts, own.m, own.kLog, own.claims) then pure ()
  else throw s!"{SHAPE}the statement's link points or rep rounds are not the plain setup's"

/-- **The last round.** The verifier sets the statement up from the files the prover sent, held to the statement's
digests, on fresh coins, with `verify`'s checks (`FlockRun.setupChecks`), holds the statement's shape to it, builds the
prover's requests from their rows (`requests`), and accepts when `Flock.verify` accepts the record it built and the two
proofs and `verify` refuses nothing after it (`FlockRun.refusals`) but a record file's coins, which the verifier flipped
here. -/
def check (pp : Params) (x : Statement) (p : Places) (count : Nat) (held : Held) : V Unit := do
  let files ← FlockRun.filesOf x 0 count held
  let I ← FlockRun.inputsOf pp.toParams (x.files.zip files |>.map fun (f, b) => (f.name, b)) FlockRun.FILES
  if let some why := ProvedScope.wideLeafWhy I.tags false false then throw why
  let (spec, sts) ← FlockRun.setupChecks false I I.tags .fresh (x.sample.map Flock.norm)
  let some st := sts[0]? | throw "the setup has no table"
  shapeOk x spec st
  let reqs ← requests pp x p spec st held
  let (text, proofs) ← record pp x p spec reqs held
  let sample := if I.tags.hm96Rows then Witness.recordDraw text else none
  Flock.verify spec (sts.map Flock.Setup.ofCircuit) text proofs
  FlockRun.refusals false I I.tags sts sample text none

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

/-- **Flock's plain run.** The prover sends the statement's files; then each of its requests (`slots`) as its rows, each
one message of the length the shape gives, after which the verifier flips the request's coins and sends them. The
verifier checks nothing before its last round, `check`. -/
def order (pp : Params) (x : Statement) : Order Unit :=
  let sl := slots pp x
  let p := places pp x
  let cs := FlockRun.chunks pp.toParams x
  (List.range cs.size).foldr (fun i rest =>
    .round { sender := .prover, receivers := [.verifier], size := cs[i]!.2, program := some FlockRun.FILE,
             compute := fun _ => pure (be64 cs[i]!.1.toUInt64 ++ be64 cs[i]!.2.toUInt64) } fun _ => rest) <|
  (List.range sl.size).foldr (fun i rest =>
    (List.range (sl[i]!.sizes.length)).foldr (fun k rest => .round (message x sl p i k) fun _ => rest)
      (flips sl[i]!.coins rest)) <|
  .last fun view => check pp x p cs.size view.held

def spec : Spec where
  id := ID
  Params := Params
  Statement := Statement
  Input := Unit
  parties := [.prover, .verifier]
  order := order

def hosted : Hosted where
  spec := spec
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

private def errorOf {α} (v : V α) : String := match v with
  | .ok _ => ""
  | .error e => e

#guard (errorOf (read #[⟨#[6]⟩] 0 "a Commit" FlockRun.commitOf)).startsWith MESSAGE
#guard (errorOf (shapeOk TOY default default)).startsWith SHAPE


end VStar.FlockPlainRun
