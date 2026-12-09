/-
A recursive run's inner bytes from the way to the plain run's last round on the device's coin tree
(`FlockPlainRun.deviceSpec` under `Core.Rec`): the challenger's live-coin part's record of the run
(`rec_live.LiveCoinPart.record`, in `rec_live.record_bytes`' form), whose tops and commit strings are the commitments the
way holds where the plain run has the prover's rows, and the inner run's record in the form `Flock.Record.decode` reads,
on the same tree and coins, which the recursive audit's every part reads beside it (`VStar.Recursive.innerHeld`).
-/
module

public import VStarRecursive.FlockPlainRun
public import Flock.RecRecord
meta import VStarRecursive.FlockPlainRun
meta import Flock.RecRecord

@[expose] public section

namespace VStar.FlockPlainInner

open Lean (Json)
open Flock
open Core (Held)
open Core.Rec (Step)
open FlockRun (Statement)
open FlockPlainRun (Params Places Slot)

/-- The way does not hold what the plain run's order has at a place. -/
def STEPS : String := "FLOCK-PLAIN-INNER-STEPS: "

/-- What the verifier under recursion holds of the inner run on the way `steps`, place by place: a message it reads,
and the commitment where the prover's message is committed; nothing at a withheld or unread one. -/
def heldOf (steps : List Step) : Held :=
  steps.toArray.map fun
    | .read b => some ⟨b, 0⟩
    | .hidden c => some ⟨c, 0⟩
    | _ => none

/-- The challenger's `Hello`: the setup's without its `coins` and its link's Σ, in its keys' order
(`RecRecord.helloW`). -/
def helloOf (spec : SessionSpec) : V RecRecord.Hello := do
  let h ← (JsonParse.parse spec.hello).mapError (s!"the setup's Hello is not JSON: " ++ ·)
  let link := (h.getObjVal? "link").toOption.getD Json.null
  let str := fun (j : Json) (k : String) => do
    let .ok s := j.getObjValAs? String k | throw s!"the setup's Hello has no {k}"
    pure s.toUTF8.toList
  let nat := fun (j : Json) (k : String) => do
    let .ok n := j.getObjValAs? Nat k | throw s!"the setup's Hello has no {k}"
    pure n
  let .ok tables := h.getObjValAs? (Array String) "tables" | throw "the setup's Hello has no tables"
  pure { digests := ← str h "digests", flavor := ← str h "flavor", m := ← nat link "m", points := ← nat link "points",
         profile := ← str h "profile", reps := ← nat h "reps", rounds := ← str h "rounds",
         tables := tables.toList.map (·.toUTF8.toList) }

/-- Coins' bytes, 16 a coin, as the record's coins. -/
def coinsOf (b : ByteArray) : V (List F128) :=
  (FlockRun.f128Hexes b).toList.mapM fun
    | .str s => f128OfHex s
    | _ => throw "a coin is not hex"

/-- The challenger's record past its link points (`RecRecord.recordFullW`'s `rest`, `rec_live.record_bytes`' form): the
link's `y`, the streams with their rounds, the count of message rows and the run's end, `finish`. -/
def restW (y : List F128) (streams : List (String × Nat)) (rows : Nat) : List UInt8 :=
  open RecRecord in
  fld 2 "y" ++ listW 2 coinStr y ++ [10] ++ sp 1 ++ [125] ++
    fld 1 "streams" ++ objW 1 id (streams.map fun (s, n) => (s.toUTF8.toList,
      objW 2 id [("parent".toUTF8.toList, strStr []), ("at".toUTF8.toList, decW 0), ("rounds".toUTF8.toList, decW n)])) ++
    fld 1 "message_rows" ++ decW rows ++ fld 1 "row_words" ++ decW ZkServer.ROW_WORDS ++ fld 1 "end" ++
    strStr "finish".toUTF8.toList ++ [10, 125]

/-- The rows of request `i` as the verifier holds them. -/
def rowsAt (sl : Array Slot) (p : Places) (held : Held) (i : Nat) : List ByteArray :=
  (List.range (sl[i]!.sizes.length)).map fun k => held.bytes (p.rows[i]! + k)

/-- **The challenger's live-coin part's record** of the plain run, from each request's commitments `rows` and coins
`coins`: the setup's `Hello` (`helloOf`), `Commit`'s level-0 top and the link points, and each rep's rounds, each its
tops, its copies of level 0, its commit string and its coins (`FlockPlainRun.entryRows`), in `rec_live`'s bytes. -/
def transcriptBy (pp : Params) (x : Statement) (spec : SessionSpec) (rows : Nat → List ByteArray)
    (coins : Nat → V ByteArray) : V String := do
  let t := FlockRun.table pp.toParams
  let n := FlockPlainRun.reps x
  let roundsOf := FlockPlainFrames.roundsAt x.m x.kLog x.claims
  let rounds ← ((List.range 2).flatMap fun k => (List.range n).map (k, ·)).mapM fun (k, j) => do
    let i := 2 + k * n + j
    let round := roundsOf[j]!
    let (tops, free) := FlockPlainRun.entryRows round (rows i)
    pure ({ stream := s!"{t}/rep{k}".toUTF8.toList, k := j, tops := tops.map (·.map (·.data.toList)),
            level0 := FlockPlainFrames.copiesOf round, commits := free.map (·.data.toList),
            n := FlockPlainFrames.coinsOf round,
            coins := ← coinsOf (← coins i) } : RecRecord.Round)
  let r : RecRecord.Record :=
    { rounds, kind := RecVStar.TRANSCRIPT_FORMAT.toUTF8.toList, tops := "hm96-sha512/v1/node-row".toUTF8.toList,
      hello := ← helloOf spec, roots := [(t.toUTF8.toList, (rows 0).map (·.data.toList))],
      points := ← coinsOf (← coins 0) }
  let y ← coinsOf (FlockRun.linkBytes FlockPlainFrames.linkFrame |>.getD .empty)
  let messageRows := (rounds.map (·.commits.length)).sum
  let bytes := RecRecord.recordFullW r (restW y [(s!"{t}/rep0", n), (s!"{t}/rep1", n)] messageRows)
  let some s := String.fromUTF8? ⟨bytes.toArray⟩ | throw "the challenger's record is not UTF-8"
  pure s

/-- Request `i`'s commitments, from the openings of the run's commitments in their order (`Core.Rec.holds`'): the
files' chunks', then each request's rows'. -/
def committedRows (pp : Params) (x : Statement) (openings : Core.Rec.Openings) (i : Nat) : List ByteArray :=
  let sl := FlockPlainRun.slots pp x
  let at_ := (FlockRun.chunks pp.toParams x).size + ((sl.extract 0 i).map (·.sizes.length)).sum
  ((openings.drop at_).take (sl[i]?.map (·.sizes.length) |>.getD 0)).map fun (m, s) =>
    FlockPlainFrames.rowCom.commit m s

/-- `transcriptBy` on the device's tree `ct`, from what the verifier holds `held`. -/
def transcript (pp : Params) (x : Statement) (spec : SessionSpec) (held : Held)
    (ct : CoinTree.Spec := FlockPlainRun.treeSpec) : V String :=
  let sl := FlockPlainRun.slots pp x
  let p := FlockPlainRun.placesBy .device pp x
  transcriptBy pp x spec (rowsAt sl p held) (FlockPlainRun.coinsBy .device sl x p · held ct)

/-- **The inner run's record** on the device's tree `ct`, from what the verifier holds `held`, in the form
`Flock.Record.decode` reads at the inner statement's setup `spec`, `st`: the setup's `Hello` with the tree's nonce and the
tree (`FlockPlainRun.treeRecord`), Σ, the link points and every round's coins the run's. What the verifier holds of the
prover's messages is their commitments, so `root_B` and each round's bytes are zeros of their lengths, with their
digests, and each proof, which the way withholds, is empty. -/
def record (pp : Params) (x : Statement) (spec : SessionSpec) (st : Flock.Stmt) (held : Held)
    (ct : CoinTree.Spec := FlockPlainRun.treeSpec) : V String := do
  let sl := FlockPlainRun.slots pp x
  let p := FlockPlainRun.placesBy .device pp x
  let t := FlockRun.table pp.toParams
  let n := FlockPlainRun.reps x
  let plan := FlockPlainRun.plan x
  let rootB := FlockPlainFrames.rootOf ((sl[0]!.sizes).map Core.Rec.zeros)
  let sh := FlockPlainRun.shapeOf pp x spec st rootB
  let streams ← (Array.range 2).mapM fun k => do
    let rs ← (Array.range n).mapM fun j => do
      let i := 2 + k * n + j
      let zero := (sl[i]!.sizes).map Core.Rec.zeros
      let some r := FlockRun.roundOf (← FlockPlainFrames.roundFrame sh k j zero)
        | throw s!"{STEPS}rep {k}'s round {j} is not a Round"
      pure (FlockRun.roundJson j plan[j]! (Core.Rec.zeros r.content.size)
        (← FlockPlainRun.coinsBy .device sl x p i held ct))
    pure (FlockRun.streamJson ⟨s!"{t}/rep{k}", "", spec.domain t k, 0⟩ rootB rs)
  let (hello, coinTree) ← FlockPlainRun.treeRecord spec p held ct
  let c : FlockRun.Commit := { rootF := spec.sigma, roots := #[(t, rootB)], publics := #[] }
  let y := FlockRun.linkBytes FlockPlainFrames.linkFrame |>.getD .empty
  FlockRun.recordText t x hello (some coinTree) c rootB (← FlockPlainRun.coinsBy .device sl x p 0 held ct) y streams
    #[.empty, .empty]

/-- The inner statement of the files at the sample `d`, set up as the recursive audit's readers set the inner run's
record up (`RecCoins.Files.sampledSpec`): its spec and its statement. -/
def innerSetup (circuit pub : ByteArray) (partition : Json) (program : Option ByteArray) (d : Json) :
    V (SessionSpec × Flock.Stmt) := do
  let st ← Flock.Stmt.setupHidden RecVStar.innerTags circuit pub RecVStar.innerTree [] (some d) (some partition) program
  pure (st.spec, st)

/-- **The inner bytes of the way `steps`** to the plain run's last round under recursion: the challenger's record and the
inner run's record (`transcript`, `record`) of what the verifier holds there (`heldOf`). -/
def ofSteps (pp : Params) (x : Statement) (spec : SessionSpec) (st : Flock.Stmt) (steps : List Step)
    (ct : CoinTree.Spec := FlockPlainRun.treeSpec) : V (String × String) := do
  let held := heldOf steps
  if held.size < (FlockPlainRun.placesBy .device pp x).last then
    throw s!"{STEPS}the way holds {held.size} places, and the run's order {(FlockPlainRun.placesBy .device pp x).last}"
  pure (← transcript pp x spec held ct, ← record pp x spec st held ct)

/-! A toy way on a small tree: its challenger's record reads back in its own format and as the recursive audit's
readers read it, and the inner run's record, whose `root_B` and rounds' bytes are zeros, decodes as `verify` decodes it
to the way's coins and link points, the only parts of it those readers take. -/

private def TOY_PARAMS : Params := { tags := Tags.circuitPlainLeaves.name, chunk := 4, proof := 128 }

private def TOY : Statement :=
  { files := #["circuit", "public", "partition", "program"].map (⟨·, 3, .empty⟩), sample := none, mPts := 20, m := 22,
    kLog := 12, claims := 6 }

private def TOY_TREE : CoinTree.Spec :=
  ⟨#["session", "circuit/rep0", "circuit/rep1"], Nat.log2 (FlockPlainRun.reps TOY) + 1,
    (FlockPlainRun.plan TOY).foldl max (FlockRun.links TOY)⟩

private def NONCE : ByteArray := ⟨(Array.range 32).map fun i => (200 + i).toUInt8⟩

private def COINS : ByteArray := ⟨(Array.range (FlockRun.coinBytes TOY_TREE)).map fun i => (i * 37 + 11).toUInt8⟩

private def TREE : ByteArray := FlockRun.tree TOY_TREE NONCE COINS

private def SL : Array Slot := FlockPlainRun.slots TOY_PARAMS TOY

private def PL : Places := FlockPlainRun.placesBy .device TOY_PARAMS TOY

/-- The way to the toy run's last round: every prover's message before the last coins a commitment of its own, the
nonce, the tree's answer and each opening read, and the two proofs withheld. -/
private def WAY : List Step := Id.run do
  let mut out : Array Step := (Array.range PL.last).map fun i =>
    .hidden (Sha512.hash (be64 i.toUInt64) ++ Sha512.hash (be64 (i + 1).toUInt64))
  out := out.set! PL.nonce (.read NONCE)
  out := out.set! PL.answer (.read (FlockRun.answerOf TOY_TREE COINS TREE))
  for i in [0:SL.size] do
    if SL[i]!.coins > 0 then
      let (s, r) := FlockPlainRun.treeAt TOY i
      out := out.set! PL.coins[i]! (.read (FlockRun.openingOf TOY_TREE NONCE COINS TREE s r (SL[i]!.coins / 16)))
  for k in [0:2] do
    out := out.set! PL.rows[2 + 2 * FlockPlainRun.reps TOY + k]! .withheld
  return out.toList

/-- The places of the prover's messages in `order` that recursion withholds: those after which the walk meets no
message of the verifier's and no run (`Core.Rec.verifierAhead`). -/
def withheldIn : {W : Type} → Core.Order W → Nat → List Nat
  | _, .round m next, i =>
    let rest := next (some (Core.Rec.zeros m.size))
    (if m.sender == .prover && !m.receivers.isEmpty && !Core.Rec.verifierAhead rest then [i] else []) ++
      withheldIn rest (i + 1)
  | _, .run .., _ => []
  | _, .last _, _ => []

-- recursion withholds the toy run's two proofs alone, the places the way withholds
#guard withheldIn (FlockPlainRun.orderBy .device TOY_PARAMS TOY) 0 ==
  WAY.zipIdx.filterMap fun | (.withheld, i) => some i | _ => none

/-- Request `i`'s coins as the tree holds them. -/
private def treeCoins (i : Nat) : ByteArray :=
  let (s, r) := FlockPlainRun.treeAt TOY i
  COINS.extract (FlockRun.roundAt TOY_TREE s r) (FlockRun.roundAt TOY_TREE s r + SL[i]!.coins)

private def SIGMA : ByteArray := ⟨Array.replicate 64 5⟩

private def SPEC : V SessionSpec := do
  pure { tables := #["circuit"], domain := fun t r => s!"{t}/toy/rep{r}", sigma := SIGMA,
         hello := ← Flock.helloOf Tags.circuitPlainLeaves SIGMA TOY.mPts (.tree TOY_TREE), mPts := TOY.mPts,
         retainRounds := true, sha512Digests := true, coinTree := some TOY_TREE }

private def INNER : V (String × String) := do ofSteps TOY_PARAMS TOY (← SPEC) default WAY TOY_TREE

/-- Each rep round's coins as the tree holds them. -/
private def WANT : V (List (List F128)) :=
  (List.range (2 * FlockPlainRun.reps TOY)).mapM fun i => coinsOf (treeCoins (2 + i))

/-- The toy run's two records as the recursive audit's readers read them: the challenger's in its own format, with
Hello's one table, each round's coins and the link points the tree's, its link (`RecVStar.innerLink`) and one commit
string a rep's message round (`RecVStar.innerCommits`); the inner run's decoded at the setup (`Record.decode`), its
`root_B` and each round's bytes zeros, its coins and points the tree's. -/
private def reads : V (List Bool) := do
  let (tt, record) ← INNER
  let some r := RecRecord.readFull tt.toUTF8.toList | throw "not in its own format"
  let tr ← (JsonParse.parse tt).mapError (s!"not JSON: " ++ ·)
  let link ← RecVStar.innerLink tr record
  let cs ← RecVStar.innerCommits tr record
  let messages := ((FlockPlainFrames.roundsAt TOY.m TOY.kLog TOY.claims).filter (FlockPlainFrames.elementsOf · > 0)).size
  let sess ← Record.decode (← SPEC) record
  let want ← WANT
  let points ← coinsOf (treeCoins 0)
  pure [(RecRecord.recordFullW r []).isPrefixOf tt.toUTF8.toList, r.hello.tables == ["circuit".toUTF8.toList],
    r.rounds.map (·.coins) == want, r.points == points, link.points.toList.flatMap (·.toList) == points,
    cs.reps.map (·.size) == #[messages, messages], sess.rootB.all (·.data.all (· == 0)),
    sess.streams.all (·.rounds.all fun r => r.bytes.any (·.data.all (· == 0))),
    (sess.streams.toList.flatMap fun s => s.rounds.toList.map (·.coins.toList)) == want,
    sess.points.toList.flatMap (·.toList) == points]

#guard reads.toOption == some (List.replicate 10 true)

private def ROW (i : Nat) : ByteArray := Sha512.hash (be64 i.toUInt64) ++ Sha512.hash (be64 (i + 7).toUInt64)

private def SALT (i : Nat) : ByteArray := (Sha512.hash (be64 (i + 99).toUInt64)).extract 0 FlockPlainFrames.rowCom.salt

/-- The toy way with each commitment of a row and a salt of its own, and those openings in the way's order. -/
private def OPENED : List Step × Core.Rec.Openings :=
  let way := WAY.zipIdx.map fun
    | (.hidden _, i) => .hidden (FlockPlainFrames.rowCom.commit (ROW i) (SALT i))
    | (s, _) => s
  (way, WAY.zipIdx.filterMap fun | (.hidden _, i) => some (ROW i, SALT i) | _ => none)

-- the prover's commitments from its openings are the ones the verifier holds, request by request
#guard (do
  let spec ← SPEC
  let held := heldOf OPENED.1
  let coins := (FlockPlainRun.coinsBy .device SL TOY PL · held TOY_TREE)
  pure ((← transcript TOY_PARAMS TOY spec held TOY_TREE) ==
    (← transcriptBy TOY_PARAMS TOY spec (committedRows TOY_PARAMS TOY OPENED.2) coins)) : V Bool).toOption == some true

end VStar.FlockPlainInner
