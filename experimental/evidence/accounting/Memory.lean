import Store
open Verity Poub

def main (args : List String) : IO Unit := do
  let [file] := args | throw (IO.userError "expected encoded P2 example")
  let b ← IO.FS.readBinFile file
  let store ← IO.ofExcept (Store.read b (b.extract 0 64))
  if (Store.read (zeros 64 ++ b.extract 64 b.size) (zeros 64)).isOk then throw (IO.userError "unbound setup")
  let j ← IO.ofExcept (Store.index store.reg (zeros 64))
  let seed := sha512 "pass".toUTF8
  if h : seed.size = 64 then
    let bits : Bits 512 := bitsOfBytes seed ∘ Fin.cast (by rw [h])
    let run := fun r b => Store.probe {store with reg := r, blocks := b} j bits
    let reg := store.reg
    let blocks := store.blocks
    unless run reg blocks false && run reg blocks true &&
        !run {reg with root := zeros 64} blocks false && !run {reg with rows := 64} blocks false &&
        !run reg (blocks.set! ((j.val+1)%4) blocks[4]!) false do throw (IO.userError "memory exchange")
  else throw (IO.userError "seed width")
  IO.println "One PoUS root, eight blocks, two PoUB positions verified."
