/-
One plain run of Flock, the argument system, as a spec: the prover's messages are the proof's content, every message of
the verifier's before its last round is coins it flips after the prover's message and sends as they are, and the last
round is `Flock.verify` on the record the verifier builds from what it holds.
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

/-- The prover's device's function. It writes the answer it is handed (nothing, for the first message) to the prover's
connection, answers each request that is no message of the spec itself (`Register` with the sample's frame it is
handed, `Hello`, `Open` and `Ping` with `Ok`), and gives the prover's next request, the frame's bytes without their
length. It is handed the two as one (`Core.Protocol.frame`). -/
def PLAIN : String := "plain"

/-! Refusals by name. -/

/-- The prover's message is not the frame the order has at its place. -/
def MESSAGE : String := "FLOCK-PLAIN-RUN-MESSAGE: "

/-- The statement's shape is not the plain setup's. -/
def SHAPE : String := "FLOCK-PLAIN-RUN-SHAPE: "

structure Params extends FlockRun.Params where
  /-- The most bytes of the prover's `Commit`, its `Link` and each of its rounds' messages. -/
  message : Nat
  /-- The most bytes of a proof's message. -/
  proof : Nat
  deriving Inhabited

def decodeParams (j : Json) : V Params := do
  pure { toParams := ← FlockRun.decodeParams j, message := ← J.nat j "message" "params", proof := ← J.nat j "proof" "params" }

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

structure Places where
  commit : Nat
  /-- The first of the link points' coins' messages. -/
  links : Nat
  link : Nat
  /-- Each rep's rounds' messages; each round's coins follow its message. -/
  rounds : Array (Array Nat)
  proofs : Array Nat
  last : Nat

/-- The places of the order's messages (`order`). -/
def places (pp : Params) (x : Statement) : Places := Id.run do
  let commit := (FlockRun.chunks pp.toParams x).size
  let link := commit + 1 + pieces (16 * links x)
  let mut at_ := link + 1
  let mut rounds := #[]
  for _ in [0:2] do
    let mut rep := #[]
    for n in plan x do
      rep := rep.push at_
      at_ := at_ + 1 + pieces (16 * n)
    rounds := rounds.push rep
  return { commit, links := commit + 1, link, rounds, proofs := #[at_, at_ + 1], last := at_ + 2 }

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

/-- A message of the prover's to the verifier, of at most `size` bytes: its device's `PLAIN`, handed `answer` of what
the prover holds and the frame that answers `Register`. -/
def message (x : Statement) (size : Nat) (answer : Held → ByteArray) : Message Unit :=
  { sender := .prover, receivers := [.verifier], size, exact := false, program := some PLAIN,
    compute := fun view => do pure (Core.Protocol.frame #[answer view.held, ← FlockRun.sampleFrame x]) }

/-- What the prover's device writes before the message at rep `k`'s round `j`: `Ok` to the `Link` before rep 0's first
round, else the coins of the round before. -/
def before (x : Statement) (p : Places) (k j : Nat) : Held → ByteArray :=
  let plan := plan x
  if j > 0 then coinsAnswer (p.rounds[k]![j - 1]! + 1) (16 * plan[j - 1]!)
  else if k == 0 then fun _ => FlockRun.OK
  else coinsAnswer (p.rounds[k - 1]!.back! + 1) (16 * plan.back!)

/-- The prover's message at place `i`, read as `what` by `parse`. -/
def read {α} (held : Held) (i : Nat) (what : String) (parse : ByteArray → Option α) : V α :=
  match parse (held.bytes i) with
  | some a => pure a
  | none => throw s!"{MESSAGE}the prover's message at {i} is not {what}"

/-- **The record**, built from what the verifier holds, in the form `Flock.Record.decode` reads: the setup's `Hello`,
no coin tree, its own coins as the link points and as each round's coins, and the prover's messages. -/
def record (pp : Params) (x : Statement) (p : Places) (spec : SessionSpec) (held : Held) :
    V (String × Array ByteArray) := do
  let t := FlockRun.table pp.toParams
  let c ← read held p.commit "a Commit" FlockRun.commitOf
  let y ← read held p.link "a Link" FlockRun.linkBytes
  let some rootB := (c.roots.find? (·.1 == t)).map (·.2) | throw s!"{MESSAGE}the prover's Commit has no root of {t}"
  let plan := plan x
  let streams ← (Array.range 2).mapM fun k => do
    let rs ← (Array.range plan.size).mapM fun j => do
      let at_ := p.rounds[k]![j]!
      let r ← read held at_ s!"rep {k}'s round {j}" FlockRun.roundOf
      pure (FlockRun.roundJson j plan[j]! r.content (coinsAt held (at_ + 1) (16 * plan[j]!)))
    pure (FlockRun.streamJson ⟨s!"{t}/rep{k}", "", spec.domain t k, 0⟩ rootB rs)
  let proofs ← (Array.range 2).mapM fun k => do
    pure (← read held p.proofs[k]! s!"the proof of rep {k}" FlockRun.proofOf).bytes
  pure (← FlockRun.recordText t x spec.hello none c rootB (coinsAt held p.links (16 * links x)) y streams proofs, proofs)

/-- The statement's shape is the setup's (`Statement.shaped`): the plan its rounds follow is the plain setup's. -/
def shapeOk (x : Statement) (spec : SessionSpec) (st : Flock.Stmt) : V Unit :=
  let own := x.shaped spec st
  if (x.mPts, x.m, x.kLog, x.claims) == (own.mPts, own.m, own.kLog, own.claims) then pure ()
  else throw s!"{SHAPE}the statement's link points or rep rounds are not the plain setup's"

/-- **The last round.** The verifier sets the statement up from the files the prover sent, held to the statement's
digests, on fresh coins, with `verify`'s checks (`FlockRun.setupChecks`), holds the statement's shape to
it, and accepts when `Flock.verify` accepts the record it built and the two proofs and `verify` refuses nothing after it
(`FlockRun.refusals`) but a record file's coins, which the verifier flipped here. -/
def check (pp : Params) (x : Statement) (p : Places) (count : Nat) (held : Held) : V Unit := do
  let files ← FlockRun.filesOf x 0 count held
  let I ← FlockRun.inputsOf pp.toParams (x.files.zip files |>.map fun (f, b) => (f.name, b)) FlockRun.FILES
  if let some why := ProvedScope.wideLeafWhy I.tags false false then throw why
  let (spec, sts) ← FlockRun.setupChecks false I I.tags .fresh (x.sample.map Flock.norm)
  let some st := sts[0]? | throw "the setup has no table"
  shapeOk x spec st
  let (text, proofs) ← record pp x p spec held
  let sample := if I.tags.hm96Rows then Witness.recordDraw text else none
  Flock.verify spec (sts.map Flock.Setup.ofCircuit) text proofs
  FlockRun.refusals false I I.tags sts sample text none

/-- The shape of the run's rounds (`FlockPlainFrames.Shape`) at the statement `x`, its setup `spec`, `st`, and
`root_B`. -/
def shapeOf (pp : Params) (x : Statement) (spec : SessionSpec) (st : Flock.Stmt) (rootB : ByteArray) :
    FlockPlainFrames.Shape :=
  let t := FlockRun.table pp.toParams
  { table := t, domain := spec.domain t, digest := (Setup.ofCircuit st).digest, rootB, m := x.m, kLog := x.kLog,
    claims := x.claims }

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

/-- **Flock's plain run.** The prover sends the statement's files; then its `Commit`, after which the verifier flips the
link points and sends them; its `Link`; each rep's rounds, each the prover's message and then the coins the verifier
flips for it; the two proofs. The verifier checks nothing before its last round, `check`. -/
def order (pp : Params) (x : Statement) : Order Unit :=
  let p := places pp x
  let cs := FlockRun.chunks pp.toParams x
  let plan := plan x
  let rep (k : Nat) (next : Order Unit) : Order Unit :=
    (List.range plan.size).foldr (fun j rest =>
      .round (message x pp.message (before x p k j)) fun _ => flips (16 * plan[j]!) rest) next
  (List.range cs.size).foldr (fun i rest =>
    .round { sender := .prover, receivers := [.verifier], size := cs[i]!.2, program := some FlockRun.FILE,
             compute := fun _ => pure (be64 cs[i]!.1.toUInt64 ++ be64 cs[i]!.2.toUInt64) } fun _ => rest) <|
  .round (message x pp.message fun _ => .empty) fun _ =>
  flips (16 * links x) <|
  .round (message x pp.message (coinsAnswer p.links (16 * links x))) fun _ =>
  rep 0 <| rep 1 <|
  .round (message x pp.proof (before x p 2 0)) fun _ =>
  .round (message x pp.proof fun _ => FlockRun.OK) fun _ =>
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

/-- The plain run under recursion with the toy commitment scheme and the toy outer argument system. -/
def recSpec : Spec := Core.SpecExample.recOf spec

def hostedRec : Hosted := Core.SpecExample.hostedRec hosted

/-! The order's places, the verifier's messages, and the named refusals. -/

private def TOY_PARAMS : Params := { tags := "verity/flock-circuit", chunk := 4, message := 64, proof := 128 }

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
#guard recSpec.id == s!"rec({ID},example/sha512,example/shown)" && recSpec.parties == [.prover, .verifier]
#guard (plan TOY).size > 0 && (plan TOY).all (· != 0)
-- every message of the verifier's before its last round is coins it sends the prover
#guard ROUNDS.all fun (s, r) => s == .prover && r == [.verifier] || s == .verifier && r == [.prover]
#guard ROUNDS.length == (places TOY_PARAMS TOY).last
#guard ((places TOY_PARAMS TOY).rounds.map (·.size)) == #[(plan TOY).size, (plan TOY).size]
#guard (ROUNDS.filter (·.1 == .prover)).length == 3 + 2 + 2 * (plan TOY).size + 2
#guard ROUNDS[(places TOY_PARAMS TOY).proofs[1]!]? == some (.prover, [.verifier])

private def errorOf {α} (v : V α) : String := match v with
  | .ok _ => ""
  | .error e => e

#guard (errorOf (read #[some ⟨⟨#[6]⟩, 0⟩] 0 "a Commit" FlockRun.commitOf)).startsWith MESSAGE
#guard (errorOf (shapeOk TOY default default)).startsWith SHAPE


end VStar.FlockPlainRun
