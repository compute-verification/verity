/-
The plain run's frames from its rows: what each of the prover's requests of Flock's plain run holds besides its rows is
a function of the statement's shape, so each request is its rows and the shape. A round's rows are its free elements'
row (`ZkServer.messageRows`) and a row a node of each tree top it commits (`ZkServer.topRows`), the form `main`'s
recursion commits; the `Commit`'s are `root_B`'s nodes, and the `Link` has none.
-/
module

public import CoreProtocol.Rec.Hm96
public import Flock.RecVStar
public import Flock.ZkServer
public import VStarRecursive.FlockRun
meta import CoreProtocol.Rec.Hm96
meta import Flock.RecVStar
meta import Flock.ZkServer
meta import VStarRecursive.FlockRun

@[expose] public section

namespace VStar.FlockPlainFrames

open Flock
open Flock.ZkServer (putReq putFrames messageRows topRows split NODE_BYTES OP_DOMAIN OP_LABEL OP_BYTES OP_OBSERVE
  OP_SQUEEZE)

/-! Refusals by name. -/

/-- A request is not the one the shape has at its place. -/
def FRAME : String := "FLOCK-PLAIN-FRAMES-FRAME: "

/-- A request's rows are not the ones the shape has at its place. -/
def ROWS : String := "FLOCK-PLAIN-FRAMES-ROWS: "

/-- What the honest prover absorbs, call by call, as Flock's plain verifier replays it (`Flock.verifyRep`), with its
values left out: those the shape fixes are named, and the rest are the rows'. -/
inductive Item where
  /-- the rep stream's domain (`Transcript.init`) -/
  | domain
  | label (l : String)
  /-- the statement's digest -/
  | digest
  /-- level 0's top, `root_B` -/
  | level0
  /-- a fresh tree top of `nodes` nodes, a row each -/
  | top (nodes : Nat)
  /-- a proof-of-work nonce, which is `0` (`Transcript.pow`) -/
  | nonce
  /-- `count` free elements, `observe_f128` (kind 1) or `observe_f128_slice` (kind 2) -/
  | observe (kind count : Nat)
  /-- a squeeze of `n` coins; one of none ends no round -/
  | squeeze (kind n : Nat)
  deriving BEq, Repr, Inhabited

/-- What a rep's rounds read of the statement: its table, each rep's domain, the statement's digest, `root_B`, and the
table's `m`, `kLog` and claims. -/
structure Shape where
  table : String
  domain : Nat → String
  digest : ByteArray
  rootB : ByteArray
  m : Nat
  kLog : Nat
  claims : Nat

def msg : List Item := [.observe 2 2, .observe 2 2]

def challenge : List Item := .squeeze 2 2 :: msg

def oodIntro (dim : Nat) : List Item := [.squeeze 2 dim, .observe 1 1] ++ msg ++ [.nonce, .squeeze 1 1]

/-- The log2 of a level's tree top's nodes: its first stratum (`fast100`). -/
def topLog (lv : Level) : Nat := lv.strata.getD 0 0

def queryLevel (lv : Level) : List Item := [.nonce, .squeeze 2 lv.q, .nonce, .squeeze 2 (Nat.log2 (lv.q - 1) + 1)]

/-- **A rep's calls**, at `m`, `kLog` and `claims` on the schedule `sch`: `bindAndZerocheck`, `lincheck`, `ringSwitch`
and `ligerito`, in their order. -/
def calls (m kLog claims : Nat) (sch : Schedule) : List Item := Id.run do
  let lv := fun (i : Nat) => sch.levels.getD i default
  let R := sch.levels.size - 1
  let zerocheck := [Item.domain, .label "flock-r1cs-v0", .digest, .level0, .label "flock-zerocheck-v0", .squeeze 2 6,
      .squeeze 2 (m - 13), .observe 2 64, .observe 2 64, .squeeze 1 1] ++
    (List.replicate (m - 6) [Item.observe 1 1, .observe 1 1, .squeeze 1 1]).flatten ++ [.observe 1 1, .observe 1 1]
  let lincheck := [Item.label "flock-lincheck-v0", .squeeze 1 1, .squeeze 1 1] ++
    (List.replicate (kLog - 6) [Item.observe 1 1, .observe 1 1, .squeeze 1 1]).flatten ++ [.observe 2 64, .squeeze 1 1]
  let ringSwitch := [Item.label "flock-pcs-open-batch-v0"] ++
    (List.replicate claims [Item.label "flock-ring-switch-v0", .observe 2 128, .squeeze 2 7]).flatten ++ [.squeeze 2 claims]
  let mut split := sch.n - sch.k0 + 1
  let mut out := zerocheck ++ lincheck ++ ringSwitch ++
    [.label "flock-ligerito-basis-f256-split-v0", .observe 1 1, .level0, .squeeze 2 sch.n, .observe 1 1, .nonce,
      .squeeze 1 1] ++ msg ++ (List.replicate sch.k0 challenge).flatten ++
    [.top (2 ^ topLog (lv 1))] ++ oodIntro split ++ oodIntro split ++ queryLevel (lv 0) ++ msg ++ [.nonce, .squeeze 1 1]
  for i in [0:R] do
    out := out ++ (List.replicate 4 challenge).flatten
    let ext := split - 4
    if i + 1 < R then
      split := ext + 1
      out := out ++ [.top (2 ^ topLog (lv (i + 2)))] ++ oodIntro split ++ oodIntro split ++ queryLevel (lv (i + 1)) ++ msg ++
        [.nonce, .squeeze 1 1]
    else
      out := out ++ List.replicate (2 ^ (ext + 1)) (.observe 1 1) ++ queryLevel (lv R) ++ [.nonce, .squeeze 1 1]
  return out

/-- The calls cut into rounds, each ending in a squeeze of coins. -/
def roundsOf (items : List Item) : Array (Array Item) :=
  let (done, open_) := items.foldl (fun (done, cur) it => match it with
    | .squeeze _ (_ + 1) => (done.push (cur.push it), #[])
    | _ => (done, cur.push it)) (#[], #[])
  if open_.isEmpty then done else done.push open_

/-- **A rep's rounds** at `m`, `kLog` and `claims`: each its calls, the last a squeeze of its coins. Every rep has the
same. -/
def roundsAt (m kLog claims : Nat) : Array (Array Item) :=
  match fast100 m with
  | some sch => roundsOf (calls m kLog claims sch)
  | none => #[]

def rounds (sh : Shape) : Array (Array Item) := roundsAt sh.m sh.kLog sh.claims

/-- `root_B`'s nodes at `m`: level 0's top's. -/
def rootNodes (m : Nat) : Nat :=
  match fast100 m with
  | some sch => 2 ^ topLog (sch.levels.getD 0 default)
  | none => 0

/-- A round's coins: its last call's. -/
def coinsOf (round : Array Item) : Nat :=
  match round.back? with
  | some (.squeeze _ n) => n
  | _ => 0

def elementsOf (round : Array Item) : Nat := round.foldl (fun n it => match it with
  | .observe _ c => n + c
  | _ => n) 0

def topsOf (round : Array Item) : List Nat := round.toList.filterMap fun
  | .top nodes => some nodes
  | _ => none

def copiesOf (round : Array Item) : Nat := round.foldl (fun n it => if it == .level0 then n + 1 else n) 0

/-- A row's bytes: each word little-endian, two bytes. -/
def rowBytes (row : Array Nat) : ByteArray :=
  row.foldl (fun b w => (b.push (w % 256).toUInt8).push (w / 256 % 256).toUInt8) .empty

/-- `rowBytes`' inverse: the bytes as little-endian words, an odd last byte its own word. -/
def wordsOf (b : ByteArray) : Array Nat :=
  (Array.range ((b.size + 1) / 2)).map fun i => (b.get! (2 * i)).toNat + 256 * (b.get! (2 * i + 1)).toNat

/-- A row's bytes, `ROW_WORDS` words: a tree top's node's, or a block of a free elements' row's. -/
def ROW_BYTES : Nat := 2 * ZkServer.ROW_WORDS

/-- The bytes of a round's rows, in order: its free elements' row where it has free elements, then a row a node of each
of its fresh tops (`ZkServer.ROW_WORDS` words each). -/
def rowSizes (round : Array Item) : List Nat :=
  let e := elementsOf round
  (if e == 0 then [] else [(16 * e + ROW_BYTES - 1) / ROW_BYTES * ROW_BYTES]) ++
    (topsOf round).flatMap fun nodes => List.replicate nodes ROW_BYTES

/-- A free element's 16 bytes from words `8 i` to `8 i + 7` of the row. -/
def elementBytes (row : Array Nat) (i : Nat) : ByteArray :=
  rowBytes ((Array.range 8).map fun j => row.getD (8 * i + j) 0)

/-- A top's bytes from its rows: each row's first 32 words, a node. -/
def topBytes (rows : List (Array Nat)) : ByteArray :=
  rows.foldl (fun b r => b ++ rowBytes (r.extract 0 32)) .empty

def framed (op kind : Nat) (b : ByteArray) : Nat × Nat × Nat × ByteArray := (op, kind, b.size, b)

/-- The frames of `round` of rep `rep`, its values from the shape and from `free`, its free elements' row, and `tops`,
the rows of its fresh tops. -/
def framesOf (sh : Shape) (rep : Nat) (round : Array Item) (free : Array Nat) (tops : List (Array Nat)) :
    V (List (Nat × Nat × Nat × ByteArray)) := do
  let mut out := #[]
  let mut at_ := 0
  let mut rest := tops
  for it in round do
    match it with
    | .domain => out := out.push (framed OP_DOMAIN 0 (sh.domain rep).toUTF8)
    | .label l => out := out.push (framed OP_LABEL 0 l.toUTF8)
    | .digest => out := out.push (framed OP_BYTES 0 sh.digest)
    | .level0 => out := out.push (framed OP_BYTES 0 sh.rootB)
    | .top nodes =>
      if rest.length < nodes then throw s!"{ROWS}a top of {nodes} nodes has {rest.length} rows"
      out := out.push (framed OP_BYTES 0 (topBytes (rest.take nodes)))
      rest := rest.drop nodes
    | .nonce => out := out.push (framed OP_BYTES 0 ⟨Array.replicate 8 0⟩)
    | .observe kind count =>
      out := out.push (OP_OBSERVE, kind, count,
        (Array.range count).foldl (fun b i => b ++ elementBytes free (at_ + i)) .empty)
      at_ := at_ + count
    | .squeeze kind n => out := out.push (OP_SQUEEZE, kind, n, .empty)
  if !rest.isEmpty then throw s!"{ROWS}{rest.length} rows past the round's tops"
  return out.toList

/-- The stream of rep `rep`. -/
def stream (sh : Shape) (rep : Nat) : String := s!"{sh.table}/rep{rep}"

/-- **Round `j` of rep `rep` from its rows**: the `Round` request, its content the round's frames (`framesOf`). -/
def roundFrame (sh : Shape) (rep j : Nat) (rows : List ByteArray) : V ByteArray := do
  let some round := (rounds sh)[j]? | throw s!"{ROWS}rep {rep} has no round {j}"
  let sizes := rowSizes round
  if rows.map (·.size) != sizes then throw s!"{ROWS}rep {rep}'s round {j}: rows of {rows.map (·.size)} bytes, not {sizes}"
  let (free, tops) := if elementsOf round == 0 then (#[], rows) else (wordsOf rows.head!, rows.tail)
  let frames ← framesOf sh rep round free (tops.map wordsOf)
  pure (putReq (.round (stream sh rep) (putFrames frames) (coinsOf round)))

/-- **Round `j` of rep `rep` cut into its rows**: the round's free elements' row and each fresh top's rows, after the
first `copiesOf` tops, which are `root_B`'s copies (`ZkServer.split`). On an honest request, `roundFrame`'s inverse. -/
def roundRows (sh : Shape) (rep j : Nat) (frame : ByteArray) : V (List ByteArray) := do
  let some round := (rounds sh)[j]? | throw s!"{FRAME}rep {rep} has no round {j}"
  let some r := FlockRun.roundOf frame | throw s!"{FRAME}rep {rep}'s round {j} is not a Round"
  if r.stream != stream sh rep || r.n != coinsOf round then throw s!"{FRAME}rep {rep}'s round {j} is not the shape's"
  let ⟨tops, free, _⟩ ← split r.content (j == 0)
  pure ((messageRows free ++ (tops.toList.drop (copiesOf round)).flatMap topRows).map rowBytes)

/-- `root_B`'s rows, a node each. -/
def commitRows (frame : ByteArray) (table : String) : V (List ByteArray) := do
  let some c := FlockRun.commitOf frame | throw s!"{FRAME}the Commit is not a Commit"
  let some rootB := (c.roots.find? (·.1 == table)).map (·.2) | throw s!"{FRAME}the Commit has no root of {table}"
  pure ((topRows rootB).map rowBytes)

/-- `root_B` from its rows. -/
def rootOf (rows : List ByteArray) : ByteArray := topBytes (rows.map wordsOf)

/-- **The `Commit` from `root_B`'s rows**: `root_F` the setup's Σ, `root_B` the one table's, and no public words, which
a circuit statement has none of (`Setup.ofCircuit`). -/
def commitFrame (sigma : ByteArray) (table : String) (rows : List ByteArray) : ByteArray :=
  putReq (.commit sigma [(table, rootOf rows)] [])

/-- **The `Link`**: `y`, the two link points' zero elements. -/
def linkFrame : ByteArray := putReq (.link ⟨Array.replicate 32 0⟩)

/-- The empty message is no row, and `commit_rows` refuses the empty row. -/
def EMPTY : String := "FLOCK-PLAIN-FRAMES-EMPTY: the row commitment commits to no empty message"

/-- **`main`'s row commitment as recursion's commitment scheme.** A message of whole words, one or more, is committed as
its row (`wordsOf`) is (`hm96-sha512/row/v1`: `ZkServer.rowDigest`'s commit string, `commit_rows`'); the empty message
is refused (`EMPTY`); any other, of odd length, is committed as `Core.Rec.hm96` commits a message, whose digest input is
no row's. -/
def rowCom : Core.Rec.Com where
  id := "hm96-sha512/row/v1"
  size := Core.Rec.hm96.size
  salt := Core.Rec.hm96.salt
  commit message salt :=
    if message.size % 2 == 0 then Flock.Hm96.Default512.commitString (ZkServer.rowDigest (wordsOf message)) salt
    else Core.Rec.hm96.commit message salt
  refusal message := if message.isEmpty then some EMPTY else none

/-! The rounds' coins are `FlockPlainRun.plan`'s, and the rows of a toy round go back to its frame. -/

private def TOY : Shape :=
  { table := "circuit", domain := fun r => s!"flock-circuit/fast100x2/rep{r}", digest := ⟨Array.replicate 32 7⟩,
    rootB := ⟨(Array.range (64 * 128)).map (·.toUInt8)⟩, m := 22, kLog := 12, claims := 6 }

#guard (rounds TOY).map coinsOf ==
  ((RecVStar.repRounds TOY.m TOY.kLog TOY.claims).map fun rs => (rs.map (·.1)).filter (· != 0)).getD #[]
private def toyRows (round : Array Item) : List ByteArray :=
  (rowSizes round).zipIdx.map fun (n, k) => ⟨(Array.range n).map fun i =>
    if k == 0 && elementsOf round > 0 && i ≥ 16 * elementsOf round then 0
    else if k > 0 || elementsOf round == 0 then (if i % 128 < 64 then (i + k).toUInt8 else 0) else (i * 3 + 1).toUInt8⟩

#guard (List.range (rounds TOY).size).all fun j =>
  let round := (rounds TOY)[j]!
  let rows := toyRows round
  match roundFrame TOY 1 j rows with
  | .ok f => (roundRows TOY 1 j f).toOption == some rows
  | .error _ => false

#guard (commitRows (commitFrame ⟨#[1]⟩ "circuit" ((topRows TOY.rootB).map rowBytes)) "circuit").toOption.map rootOf ==
  some TOY.rootB

private def errorOf {α} (v : V α) : String := match v with
  | .ok _ => ""
  | .error e => e

#guard (errorOf (roundFrame TOY 0 0 [⟨#[1]⟩])).startsWith ROWS
#guard rowCom.refusal .empty == some EMPTY && rowCom.refusal ⟨#[0, 0]⟩ == none && rowCom.refusal ⟨#[1]⟩ == none
#guard (errorOf (roundRows TOY 0 0 ⟨#[6]⟩)).startsWith FRAME

end VStar.FlockPlainFrames
