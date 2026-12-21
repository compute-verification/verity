import Trivial
import Constructions.Flock.Plain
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

private def challenge (path : System.FilePath) (start : Bool) (p : Public) : IO Challenges := do
  pin path start "declaration" (bytesOfBits p.root)
  let a ← IO.ofExcept (bits firstWidth (← field path start "first" firstWidth))
  let some s := select p p.root a | throw (IO.userError "first subset")
  pin path start "intermediate" s.digest
  let b ← IO.ofExcept (bits secondWidth (← field path start "second" secondWidth))
  return ⟨a,← IO.ofExcept (bits 64 s.digest),b⟩

private def readProofs (table : String) (session : System.FilePath) : IO Proofs := do
  let a ← Fixture.send bound table 0 (← IO.FS.readBinFile (session / "circuit.rep0.bin"))
  let b ← Fixture.send bound table 1 (← IO.FS.readBinFile (session / "circuit.rep1.bin"))
  return fun i => if i == 0 then a else b

private def changeByte (b : ByteArray) := b.set! 0 (b[0]! ^^^ 1)

def main (args : List String) : IO Unit := do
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
  let c ← challenge path start p
  let some claim := request (select p p.root c.first) c.intermediate c.second
    | throw (IO.userError "second subset")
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
  let proof : Joint.Proof Proofs := Verity.Flock.proofs (8*bound) fun target frames =>
    target.body == body && (check profile (sample target.heads) text (n := bound) frames).isOk
  let verify := fun d t => Joint.run proof ((),()) d t w
  let root ← IO.FS.readBinFile (path / "declaration")
  let arrivals := Link.expected (k := 32) (← IO.ofExcept (bits 64 root))
  let next ← IO.ofExcept (verifyPeriod window I.publicFile encoded openings prior root salt c ps arrivals proof ((),()) w)
  let changed ← IO.ofExcept (declare I.publicFile store (changeByte prior) salt ps)
  let mid ← IO.ofExcept (bits 64 (changeByte (bytesOfBits c.intermediate)))
  if verify changed c || verify p {c with intermediate := mid} then
    throw (IO.userError "changed sample inputs")
  -- Both tiles just passed alone. Swapping their positions must fail on the shared inputs.
  let swapped := fun i : Fin 2 => ps (i+1)
  let .error "operand correspondence" := batch rows salt swapped
    | throw (IO.userError "swapped products")
  if Example.Projection.policy 64 1023 || (operands body (changeByte openings)).isOk ||
      (register encoded (changeByte rows.right)).isOk ||
      (← IO.ofExcept (network window p.root (Link.late (k := 32) p.root))) then
    throw (IO.userError "joint negative controls")
  IO.FS.writeBinFile (path / "next") next
  IO.println s!"Period {window} passed. RoPE 32 → 24 → 16, two Flock replies, two Pearl+ tiles, P2 storage and position {window%2}, egress."
  IO.println "Refused tighter policy, changed opening, changed registered operand, swapped tiles, changed prefix, changed intermediate digest and delayed egress."
  -- Independent test after the verdict. This cannot replace Flock.
  let disclosed ← IO.FS.readBinFile (path / "trivial")
  let test := Joint.run Trivial.proof () p c
  unless test (← IO.ofExcept (bits Trivial.disclosed disclosed)) &&
      !test (← IO.ofExcept (bits Trivial.disclosed (changeByte disclosed))) do
    throw (IO.userError "trivial proof comparison")
  IO.println "Trivial proof system — testing only. Same sample passed, changed opening refused."
