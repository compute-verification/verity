import evidence.legacy.Constructions.Flock.Protocol
import Trivial
import evidence.Constructions.Flock.Plain
import Fixture

open Verity Joint
open Verity.Flock.Plain
private abbrev bound := 2^20
private abbrev Proofs := Fin 2 → Bits (8*bound)

private def field (path : System.FilePath) (start : Bool) (name : String) (n : Nat) : IO ByteArray := do
  if start then IO.FS.writeBinFile (path / name) (← IO.getRandomBytes n.toUSize)
  let b ← IO.FS.readBinFile (path / name)
  unless b.size == n do throw (IO.userError name)
  return b

private def pin (path : System.FilePath) (start : Bool) (name : String) (b : ByteArray) : IO Unit := do
  if start then IO.FS.writeBinFile (path / name) b
  else unless (← IO.FS.readBinFile (path / name)) == b do throw (IO.userError s!"changed {name}")

-- A send is persisted before the next challenge can be requested.
private def challenge (path : System.FilePath) (start : Bool) (p : Public) :
    IO (Challenges × Claim) := do
  let index ← IO.mkRef 0
  let next := fun (kind : String) => do
    let i ← index.get
    index.set (i+1)
    return s!"{i}-{kind}"
  let fresh := fun (k : Exchange.Key) => do
    let b ← field path start (← next "challenge") (k.width/8)
    if h : k.width = 8*b.size then return some (Bits.ofBytes b ∘ Fin.cast h)
    throw (IO.userError "sampling width")
  let commit := fun first (_ : Unit) => ((select p p.root first).bind fun s =>
    (bits 64 s.digest).toOption).getD (fun _ => false)
  let (result,s) := Exchange.buildWith (Joint.sample (I := fun _ => Unit) p (fun _ => p.root) commit)
  let h ← s.drive Exchange.prover () ()
    (fun _ b => do pin path start (← next "commitment") (Bits.toBytes b)) fresh
  let some (some chosen) := result.run h.history | throw (IO.userError "sample")
  unless h.verdict == some true do throw (IO.userError "sample verdict")
  return (chosen.challenges,chosen.claim)

private def readProofs (table : String) (session : System.FilePath) : IO Proofs := do
  let a ← Fixture.send bound table 0 (← IO.FS.readBinFile (session / "circuit.rep0.bin"))
  let b ← Fixture.send bound table 1 (← IO.FS.readBinFile (session / "circuit.rep1.bin"))
  return fun i => if i == 0 then a else b

private def changeByte (b : ByteArray) := b.set! 0 (b[0]! ^^^ 1)

def main (args : List String) : IO Unit := do
  if args == ["--rows"] then
    return ← IO.println (Lean.toJson ((← IO.ofExcept layout).map Fin.val)).compress
  let [mode,dir,period] := args | throw (IO.userError "expected mode, directory, period")
  let some window := period.toNat? | throw (IO.userError "period")
  let start := mode == "--start"
  unless start || mode == "--finish" do throw (IO.userError "mode")
  let path := System.FilePath.mk dir
  let #[(_,circuit),(_,pub),(_,partition),(_,program)] ← Fixture.readFiles (path / "stage")
    | throw (IO.userError "expected four statement files")
  let I ← IO.ofExcept (inputs circuit pub partition program)
  let profile ← IO.ofExcept (prepare I 16)
  unless profile.population == 32 do throw (IO.userError "unexpected population")
  let some nl := _root_.Flock.findByte I.publicFile 10 | throw (IO.userError "public header")
  let body := I.publicFile.extract (nl+1) I.publicFile.size
  let openings ← IO.FS.readBinFile (path / "openings")
  let rows ← IO.ofExcept (operands body openings)
  let encoded ← IO.FS.readBinFile (path / "store")
  let store ← IO.ofExcept (register encoded rows.right)
  let prior ← IO.FS.readBinFile (path / "prior")
  let salt ← field path start "work-salt" 64
  let product : Fin 2 → IO Product := fun i => do
    let file := path / s!"tile-{(i : Fin 2).val}"
    if start then IO.FS.writeBinFile file (← IO.ofExcept (produce rows salt i)).encode
    IO.ofExcept (decodeProduct salt (← IO.FS.readBinFile file))
  let a ← product 0
  let b ← product 1
  let ps := fun i : Fin 2 => if i == 0 then a else b
  let p ← IO.ofExcept (declare I.publicFile store prior salt ps)
  let (c,claim) ← challenge path start p
  let sample := fun ids : Joint.Heads => subset 32 (Array.ofFn fun i => (ids i).val)
  let selected := sample claim.heads
  if start then
    IO.FS.writeFile (path / "sample.json") selected.compress
    return
  let (_,t) ← IO.ofExcept (setup profile selected)
  let (_,checkedBody,_) ← _root_.Rows.inspect I (some selected) t
  unless checkedBody == body do throw (IO.userError "row source")
  let session := path / "session"
  let w ← readProofs I.tags.table session
  let text ← IO.FS.readFile (session / "session.json")
  let proof : Joint.Proof (Fin 2 → Option (Bits (8*bound))) :=
    Exchange.flock Exchange.prover (fun j x => x.proof j) fun target a b =>
      target.body == body && (check profile (sample target.heads) text (n := bound) (a,b)).isOk
  let wire := fun j => (ps j).wire
  let arrivals := Link.expected (k := 32) p.root
  let frames := fun i => some (w i)
  let verify := fun d coins replies obs => do
    let run ← play window store d coins rows replies obs proof frames
    return run.verdict == some true
  unless ← IO.ofExcept (verify p c wire arrivals) do throw (IO.userError "joint period")
  -- Abort between Flock frames. Neither the first frame nor the refusal
  -- is routed to the memory attester. It still completes both checks.
  let stopped ← IO.ofExcept (play window store p c rows wire arrivals proof
    (fun i => if i == 0 then some (w i) else none))
  let reports := stopped.sent.filter fun m =>
    m.sender == Exchange.memoryAttester && m.recipients == [Exchange.verifier]
  unless stopped.verdict.isNone && reports.length == 2 &&
      reports.all (fun m => m.data.any (fun b => List.ofFn b == [true])) &&
      (stopped.localState Exchange.memoryAttester).faults.isEmpty &&
      (stopped.localState Exchange.memoryAttester).history.all (·.data.isSome) do
    throw (IO.userError "Flock abort affected the memory attester")
  IO.println "Flock abort left the verifier incomplete. Both independent memory reports passed."
  let changed ← IO.ofExcept (declare I.publicFile store (changeByte prior) salt ps)
  let mid ← IO.ofExcept (bits 64 (changeByte (Bits.toBytes c.intermediate)))
  let swapped := fun i : Fin 2 => wire (i+1)
  let refused := fun (result : Except String Bool) => result.toOption != some true
  unless refused (verify changed c wire arrivals) &&
      refused (verify p {c with intermediate := mid} wire arrivals) &&
      refused (verify p c swapped arrivals) &&
      refused (verify p c wire (Link.late (k := 32) p.root)) do
    throw (IO.userError "joint negative controls")
  if Example.Projection.policy 64 1023 || (operands body (changeByte openings)).isOk ||
      (register encoded (changeByte rows.right)).isOk then
    throw (IO.userError "statement negative controls")
  IO.FS.writeBinFile (path / "next") (Bits.toBytes p.root)
  IO.println s!"Period {window} passed. RoPE 32 → 24 → 16, two Flock replies, two Pearl+ tiles, P2 storage and position {window%2}, egress."
  IO.println "Refused tighter policy, changed opening, changed registered operand, swapped tiles, changed prefix, changed intermediate digest and delayed egress."
  -- Independent test after the verdict. This cannot replace Flock.
  let disclosed ← IO.FS.readBinFile (path / "trivial")
  let transparent : Joint.Proof (Bits (8*Trivial.disclosed)) := fun req => do
    let msg ← Exchange.publish (pure fun w => .pure w.proof)
    Exchange.check ((fun st b _ => st.any fun x =>
      Trivial.directCheck x.body x.heads (Bits.toBytes b)) <$> req <*> msg)
  let test := fun v => (play window store p c rows wire arrivals transparent v).toOption.any
    fun r => r.verdict == some true
  unless test (← IO.ofExcept (bits Trivial.disclosed disclosed)) &&
      !test (← IO.ofExcept (bits Trivial.disclosed (changeByte disclosed))) do
    throw (IO.userError "trivial proof comparison")
  IO.println "Trivial proof system — testing only. Same sample passed, changed opening refused."
