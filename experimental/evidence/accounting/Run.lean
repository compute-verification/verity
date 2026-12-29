import Store
import evidence.Constructions.Accounting.Compute
import evidence.Constructions.Accounting.Network

open Verity

section
open NetworkVerifier Verity.Link

private def exchange (target actual : ByteArray) : Bool :=
  if h : actual.size = 64 then
    let msg : Bits 512 := Bits.ofBytes actual ∘ Fin.cast (by rw [h])
    let I := Exchange.roles Unit ByteArray Unit (Bits 512)
    let proof := Exchange.build (Link.certificate (I := I) id id)
    let x := Exchange.assign () target () msg
    (proof.simulate Exchange.parties (fun i _ => x i) (fun _ _ => none)).toOption.any
      fun r => r.verdict == some true
  else false

private def networkTest : IO Unit := do
  let x : Bits (16*16) := fun i => i.val % 11 == 0
  let grid := fun obs => Link.release 2 (some []) (n := 32) (k := 16) obs
  let onTime := grid (Link.expected x)
  let late := grid (Link.late x)
  unless onTime.carry.any List.isEmpty && late.carry.any List.isEmpty && (grid (Link.overflow x)).carry.isNone do
    throw (IO.userError "window failed")
  let expected ← IO.ofExcept (headOf 7 (Link.scheduled x))
  let observed ← IO.ofExcept (headOf 7 onTime.grid)
  let delayed ← IO.ofExcept (headOf 7 late.grid)
  let signable := message ⟨Array.replicate 16 1⟩ ⟨Array.replicate 32 2⟩ ⟨Array.replicate saltBytes 3⟩
  let target ← IO.ofExcept (signable expected)
  unless exchange target (← IO.ofExcept (signable observed)) && observed.root == delayed.root &&
      !exchange target (← IO.ofExcept (signable delayed)) &&
      !exchange target (← IO.ofExcept (signable {observed with window := 8})) do
    throw (IO.userError "network commitment")
  IO.println "Same frames and root, distinct messages to sign for delayed traffic and changed window."
end

section
open Verity.PearlPlus PouwCommit

private def computeTest : IO Unit := do
  let row := fun side => ByteArray.mk <| (Array.range (4*k)).map fun i =>
    match i % 4 with
    | 2 => (i/4*13 + side).toUInt8
    | 3 => if (i/4+side)%3 == 0 then 191 else 63
    | _ => 0
  let blind := fun x => ByteArray.mk (Array.replicate HM96_SALT x)
  let (p,wire) ← IO.ofExcept (prepare ⟨Array.replicate 64 3⟩ (row 1) (row 2) (blind 1) (blind 2) (blind 4))
  let width := 4*k + HM96_SALT
  let a := wire.extract 0 width
  let b := wire.extract width (2*width)
  let t := wire.extract (2*width) size
  if h : wire.size = size then
    let w : Bits (8*size) := Bits.ofBytes wire ∘ Fin.cast (by rw [h])
    let I := Exchange.roles (Bits (8*size)) Unit Unit Unit
    let proof := Exchange.build (proveTile (I := I) p id (fun _ => true))
    let x := Exchange.assign w () () ()
    let r ← IO.ofExcept (proof.simulate Exchange.parties (fun i _ => x i) (fun _ _ => none))
    unless r.verdict == some true do throw (IO.userError "Pearl+ tile")
  else throw (IO.userError "opening length")
  unless verifyTile p (b ++ b ++ t) == .fail "activation opening" &&
      verifyTile p (a ++ a ++ t) == .fail "weight opening" &&
      verifyTile p (a ++ b ++ t.set! 64 0) == .fail "transcript opening" do
    throw (IO.userError "commitment mismatch")
  IO.println "Pearl+ checked the opened operands and transcript. All three substitutions refused."
end

section
open Poub

private def memoryTest (args : List String) : IO Unit := do
  let [file] := args | throw (IO.userError "expected encoded P2 example")
  let b ← IO.FS.readBinFile file
  let store ← IO.ofExcept (Store.read b (b.extract 0 64))
  if (Store.read (zeros 64 ++ b.extract 64 b.size) (zeros 64)).isOk then throw (IO.userError "unbound setup")
  let j ← IO.ofExcept (Store.index store.reg (zeros 64))
  let seed := sha512 "pass".toUTF8
  if h : seed.size = 64 then
    let bits : Bits 512 := Bits.ofBytes seed ∘ Fin.cast (by rw [h])
    let run := fun r b => Store.probe {store with reg := r, blocks := b} j bits
    let reg := store.reg
    let blocks := store.blocks
    unless run reg blocks false && run reg blocks true &&
        !run {reg with root := zeros 64} blocks false && !run {reg with rows := 64} blocks false &&
        !run reg (blocks.set! ((j.val+1)%4) blocks[4]!) false do throw (IO.userError "memory exchange")
  else throw (IO.userError "seed width")
  IO.println "One PoUS root, eight blocks, two PoUB positions verified."
end

def main (args : List String) : IO Unit := do
  networkTest
  computeTest
  memoryTest args
