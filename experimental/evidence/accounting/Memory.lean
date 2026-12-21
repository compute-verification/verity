import Constructions.Accounting.Memory
import PousVerifier.Challenge
open Verity Verity.P2Store Party Poub Poub.P2 PousVerifier

private def trial (reg : Poub.P2.Registration) (blocks leaves : Array ByteArray)
    (j : Fin 8) (q : Bool) : Bool :=
  let seed := sha512 "pass".toUTF8
  if h : seed.size = 64 then
    let bits : Bits 512 := bitsOfBytes seed ∘ Fin.cast (by rw [h])
    run bits
  else false
where
  run (bits : Bits 512) : Bool :=
    let x : ∀ p, input p
      | prover => (blocks,leaves,zeros SALT_BYTES)
      | attester 0 => (reg,j,bits,fun _ => q)
      | verifier | attester (_+1) => ()
    let a := P2Store.protocol (O := fun _ => Unit)
    a.run x (a.order.assign (fun _ => ()) (fun _ => false))

def main (args : List String) : IO Unit := do
  let [file] := args | throw (IO.userError "expected encoded P2 example")
  let b ← IO.FS.readBinFile file
  unless b.size == 88 + 8*BLOCK_BYTES do throw (IO.userError "store size")
  let commitment := b.extract 0 64
  let salt := b.extract 64 88
  let blocks := (Array.range 8).map fun j => b.extract (88+j*BLOCK_BYTES) (88+(j+1)*BLOCK_BYTES)
  let setup := fun c => P2Store.register "cpu".toUTF8 c salt blocks
  let (reg,leaves) ← IO.ofExcept (setup commitment)
  if (setup (zeros 64)).isOk then throw (IO.userError "unbound setup")
  let epoch := zeros 32
  let source := zeros 64
  let key := Challenge.auditKey source (Challenge.auditId source epoch 0) epoch reg.root salt
  let some j := Challenge.index key reg.blocks 0 | throw (IO.userError "challenge")
  if h : j < 8 then
    let run := fun r b => trial r b leaves ⟨j,h⟩
    unless run reg blocks false && run reg blocks true &&
        !run {reg with root := zeros 64} blocks false && !run {reg with rows := 64} blocks false &&
        !run reg (blocks.set! ((j+1)%4) blocks[4]!) false do throw (IO.userError "memory exchange")
  else throw (IO.userError "index")
  IO.println "One PoUS root, eight blocks, two PoUB positions verified."
