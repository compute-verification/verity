import evidence.Constructions.Flock.Session
import evidence.Constructions.Subset
import verity.protocols.proof.SPOT
import evidence.Examples.Rounds.Disclosure
import evidence.Examples.Rounds.Parties
import verity.runtime.Runtime

/-! CPU replay of the plain Flock fixture. Each stage-one block groups two
independent instances. Omit one pair, then sample sixteen of the thirty
remaining children. The fixture has one batched argument for those sixteen.
The public profile fixes the schedule before sampling. Only the prover
and the coin provider use the recorded answers. -/
set_option autoImplicit false
open Verity Verity.Flock Verity.Flock.Argument Rounds

namespace Playback
open Lean (Json)
open _root_.Flock (V unhex)

def need (b : Bool) (why : String) : IO Unit := unless b do throw (IO.userError why)

def provider (sent : Array (Option Message)) {p : Party} {α : Type} : Ask p α → Except String (Option α)
  | .reply i | .coins i => pure sent[i]?.join

def field (j : Json) (path : List String) : V Json := path.foldlM (fun j k => j.getObjVal? k) j
def bytes (j : Json) (path : List String) : V ByteArray := do unhex (← (← field j path).getStr?)
/-- Field elements in the byte order of a message. -/
def join (j : Json) : V ByteArray := do
  (← j.getArr?).foldlM (fun b x => return b ++ ⟨(← unhex (← x.getStr?)).data.reverse⟩) .empty

/-- One message per turn, with the number of coins the record lists per round. -/
def recorded (table : String) (bound : Nat) (j : Json) (proofs : Array ByteArray) :
    V (Array ByteArray × List Nat) := do
  let mut m := #[← bytes j ["coin_tree","nonce"],
    (← bytes j ["coin_tree","root"]) ++ (← bytes j ["coin_tree","key"]),
    ← bytes j ["link","root_b",table]]
  let points ← (← (← field j ["link","points"]).getArr?).mapM join
  m := m.push (points.foldl (· ++ ·) .empty) |>.push (← join (← field j ["link","y"]))
  let mut plan := []
  for s in ← (← field j ["streams"]).getArr? do
    let rounds ← (← field s ["rounds"]).getArr?
    plan ← rounds.toList.mapM fun r => do (← field r ["n"]).getNat?
    for r in rounds do
      m := m.push (← bytes r ["msg"]) |>.push (← join (← field r ["coins"]))
  for (proof,r) in proofs.zipIdx do
    let some frame := encodeProof bound table r proof | throw "proof too large"
    m := m.push (bytesOfBits frame)
  return (m,plan)

-- The public inputs and the verifier schedule come from the stage files.
-- Only the playback provider reads recorded answers.
def load (path : System.FilePath) : IO (Setting × Array (Option Message) × ByteArray × ByteArray) := do
  let stage := path / "stage"
  let session := path / "session"
  let pub ← IO.FS.readBinFile (stage / "pub-32.bin")
  let some stop := pub.data.toList.findIdx? (· == 10) | throw (IO.userError "public header")
  let rows := pub.extract (stop + 1) pub.size
  let files ← IO.ofExcept (Verity.Flock.Plain.inputs (← IO.FS.readBinFile (stage / "circuit.txt")) pub
    (← IO.FS.readBinFile (stage / "partition.json")) (← IO.FS.readBinFile (stage / "program.json")))
  let profile ← IO.ofExcept (Verity.Flock.Plain.prepare files 16)
  -- Derive the dimensions on the public representative used by Plain.prepare.
  let s ← IO.ofExcept (setting profile (Verity.Flock.Plain.subset 32 (Array.range 16)))
  let table := files.tags.table
  let json ← IO.ofExcept (Json.parse (← IO.FS.readFile (session / "session.json")))
  let proofs ← #["rep0","rep1"].mapM fun r => IO.FS.readBinFile (session / s!"{table}.{r}.bin")
  let (m,plan) ← IO.ofExcept (recorded table s.schedule.bound json proofs)
  need (plan == s.schedule.plan && m.size == s.schedule.turns.length &&
    profile.population == 32 && rows.size == 32*3*128) "different fixture profile"
  return (s,(m.map (some ∘ ofBytes)).modify 1 (·.map (·.dropLast)),pub,rows)

end Playback

private abbrev Graph := Interaction Ask "prover" "verifier"

-- This test sets a public ceiling of 12 KiB for an intermediate reply.
-- A single one bit followed by zeros makes the length unambiguous.
-- The two final proofs already have Flock's fixed-width frame.
private def limit := 12 * 1024 * 8
private def pack (m : Message) : Option Message := do
  guard (m.length ≤ limit)
  return m ++ true :: List.replicate (limit - m.length) false

private def unpack (m : Message) : Option Message := do
  let true :: rev := m.reverse.dropWhile (!·) | none
  return rev.reverse

private def decode (turns : Array Turn) (messages : List Message) : Option (List Message) :=
  messages.zipIdx.mapM fun (m,i) => do
    match ← turns[i]? with
    | .reply => if i+2 < turns.size then unpack m else some m
    | .coins _ => some m

-- Rebuild the statement for the selected instances. A different schedule
-- or an invalid encoding is a refusal, even for an otherwise valid proof.
private def verify (profile : Plain.Profile) (schedule : Schedule) (statement : Message)
    (replies : List Message) : Bool := Id.run do
  let some chosen := toBytes statement | return false
  unless chosen.size == 16 do return false
  let some ms := decode schedule.turns.toArray replies | return false
  let .ok s := setting profile (Plain.subset profile.population (chosen.data.map UInt8.toNat))
    | return false
  return s.schedule == schedule && (decision s ms).isOk

private def flock (profile : Plain.Profile) (schedule : Schedule) : Graph (Fin 1) (Fin 1) :=
  let turns := schedule.turns.toArray
  let body := fun i : Fin turns.size =>
    let op : Move Ask "prover" "verifier" 1 := match turns[i] with
      | .reply =>
        if i.val+2 < turns.size then .reply (limit+1) (.reply (4+i)) fun x _ => pack x
        else .reply (8*schedule.bound) (.reply (4+i)) fun x _ => some x
      | .coins w => .challenge (.coins (4+i),w)
    -- Keep the preceding message as the carry and each turn as an output.
    (Dataflow.letOp (.action op) (fun _ => Sum.inl ())
      (.ret fun _ => .inr ()) : Graph (Unit ⊕ Empty) (Unit ⊕ Unit))
  let run := (Dataflow.scan body).rewire (J := Fin 1)
    (Sum.elim (fun _ => 0) fun x => Empty.elim x.2)
  let check := fun xs : Fin (turns.size+1) → Message =>
    [verify profile schedule (xs 0) (List.ofFn fun i => xs i.succ)]
  let finish : Graph (Fin (turns.size+1)) (Fin 1) :=
    .letOp (.action (.compute check)) id (.ret fun _ => .inr ())
  (finish.rewire (Fin.cases (.inl 0) fun i => .inr (.inr (i,())))).comp run.withInput

private def partition := SPOT.Partition.uniform 16 2
private def design := SPOT.omitOne 16 2 16

private def childRoot (rows : ByteArray) (parents : List (Fin 16)) : Message :=
  let bytes := parents.foldl (fun acc b =>
    let i := (SPOT.Partition.index b (0 : Fin 2)).val
    acc ++ rows.extract (384*i) (384*(i+partition.children b))) ByteArray.empty
  ofBytes (_root_.Flock.Sha512.hash bytes)

private def exampleGraph (s : Setting) (root : Message)
    (rows : ByteArray) : Graph (Fin 0) Unit :=
  -- Each local statement names one instance. The fixture packs the
  -- complete list of byte-sized indices into one proof statement.
  let encode := fun (_ t : Message) (a : Fin 16) =>
    let expected := childRoot rows (design.stageOne a)
    fun (b : Fin 16) (k : Nat) => do
      guard (expected == t)
      if h : k < partition.children b then
        let i := SPOT.Partition.index b (⟨k,h⟩ : Fin 2)
        return ofBytes ⟨#[i.val.toUInt8]⟩
      else none
  let proof : Graph (Fin 1) Unit :=
    spot (.reply 2) (.coins 1,4) (.coins 3,8 * SPOT.challengeBytes 30 16)
      512 (fun x _ _ => some x) (fun d => if d == root then some ⟨partition.children, design⟩ else none)
      (SPOT.Table.lookup (List.finRange 16)) toBytes encode 1
      (fun _ => flock s.profile s.schedule) (some 8)
  .step (n := 0) (.reply 512 (.reply 0) fun x _ => some x) #v[] proof

-- These two public challenges reproduce the fixture's sample. The first
-- omits instances 22 and 23. The second indexes the remaining children.
private def second (sample : Array Nat) : Message :=
  ofBytes ⟨Array.ofFn (n := SPOT.challengeBytes 30 16) fun i =>
    let j := i.val / 9
    let a := sample.getD j 0
    if i.val % 9 == 8 then (a - (if a > 23 then 2 else 0) - j).toUInt8 else 0⟩

def main (args : List String) : IO Unit := do
  let [path] := args.map System.FilePath.mk | throw (IO.userError "expected plain-tree fixture")
  let sample := #[0,3,5,6,9,10,11,12,13,14,16,18,20,21,27,31]
  let (setting,answers,pub,rows) ← Playback.load path
  IO.eprintln "Loaded the recorded statement and replies"
  let root := ofBytes (_root_.Flock.Sha512.hash pub)
  let n := answers.size
  let graph := exampleGraph setting root rows
  let fixed := normalize graph
  let rounds := fixed.slots.length + 1
  let sent := #[some root,some [true,true,false,true],some (childRoot rows (design.stageOne 11)),some (second sample)] ++ answers
  let challengeWidths := fixed.challenges.map Prod.snd
  Playback.need (challengeWidths == [4,8 * SPOT.challengeBytes 30 16] ++
    setting.schedule.coinTurns.map Prod.snd && rounds == 4+n+1) "changed Flock schedule"
  IO.eprintln s!"Checked the normalized schedule of {rounds} rounds"
  let out ← IO.ofExcept (runFlow graph Move.action (Playback.provider sent) (fun _ _ => pure ()) Fin.elim0)
  Playback.need (out () == some [true]) "direct Flock verdict"
  IO.eprintln s!"Direct SPOT over Flock passed, {n} Flock messages"
  let .ok scheduled := fixed.graph | throw (IO.userError "normalized graph")
  let checked ← IO.ofExcept (runFlow scheduled (fun op => op) (Playback.provider sent)
    (fun _ _ => throw "unresolved branch") Fin.elim0)
  Playback.need (checked () == some [true]) "normalized graph verdict"
  IO.eprintln "Normalized graph over Flock passed"
  -- The transparent test sends each opening back to the verifier.
  -- Fresh request indices after the recording supply empty test randomness.
  let .ok hidden := fixed.conceal (fun i => .reply (sent.size+i)) (fun _ m _ => m)
    | throw (IO.userError "concealing Flock")
  let .ok wrapped := hidden.recurse (Rounds.Examples.discloseGraph "prover" "verifier")
    | throw (IO.userError "outer graph")
  let provided := sent ++ Array.replicate (hidden.privateSize / 2) (some [])
  let result ← IO.ofExcept (runFlow wrapped (fun op => op) (Playback.provider provided)
    (fun _ _ => throw "unresolved branch") Fin.elim0)
  Playback.need (result () == some [true]) "transparent recursive verdict"
  IO.eprintln "Transparent recursion over Flock passed"
  let separate ← Rounds.Examples.separate wrapped
    (fun request => IO.ofExcept (Playback.provider provided request)) Fin.elim0
  Playback.need (separate () == result ()) "separate recursive parties"
  IO.eprintln "Separate prover and verifier agreed with transparent recursion"
  let .ok transcript := fixed.transcript | throw (IO.userError "normalized transcript")
  let messages ← IO.ofExcept (runFlow transcript id (Playback.provider sent)
    (fun _ _ => throw "unresolved branch") Fin.elim0)
  let h := Array.ofFn messages
  let actual := (h.extract 4 (4+n)).toList.mapM id
  Playback.need (h.extract 0 4 == sent.extract 0 4 &&
    actual.bind (decode setting.schedule.turns.toArray) == answers.toList.mapM id)
    "normalized run changed messages"
  IO.eprintln s!"Normalized replay matched all messages and {challengeWidths.length} challenges"
  let check := fun m => (runFlow wrapped (fun op => op) (Playback.provider m)
    (fun _ _ => throw "unresolved branch") Fin.elim0).toOption.bind (· ()) == some [false]
  Playback.need (check (provided.modify 2 (·.map fun m => m.modify 0 (!·)))) "changed stage-two commitment"
  IO.eprintln "Refused a changed stage-two commitment"
  -- Both tapes have the required width. Every all-ones word is
  -- rejected for a population of 30. The all-zeros tape selects 0..15.
  let tape := fun bit => List.replicate (8 * SPOT.challengeBytes 30 16) bit
  let sampleFrom := fun bit => (toBytes (tape bit)).bind (design.stageTwo 11)
  Playback.need ((sampleFrom true).isNone && check (provided.set! 3 (some (tape true))))
    "exhausted stage-two sample"
  IO.eprintln "Refused an exhausted stage-two sample"
  Playback.need ((sampleFrom false).isSome && check (provided.set! 3 (some (tape false))))
    "different stage-two sample"
  IO.eprintln "Refused a different stage-two sample"
  Playback.need (check (provided.modify (3+n) (·.map fun m => m.modify 256 (!·)))) "altered Flock proof frame"
  IO.println "Refused a changed proof frame"
