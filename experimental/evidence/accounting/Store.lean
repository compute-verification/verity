import Constructions.Accounting.Memory
import PousVerifier.Challenge

open Verity Party Poub.P2

structure Store where
  reg : Registration
  blocks : Array ByteArray
  leaves : Array ByteArray

/-- Read the eight-block CPU fixture against a supplied commitment. -/
def Store.read (encoded expected : ByteArray) : Except String Store := do
  unless encoded.size == 88 + 8*BLOCK_BYTES do throw "store size"
  unless expected == encoded.extract 0 64 do throw "registered operand"
  let blocks := (Array.range 8).map fun j => encoded.extract (88+j*BLOCK_BYTES) (88+(j+1)*BLOCK_BYTES)
  let (reg,leaves) ← P2Store.register "cpu".toUTF8 expected (encoded.extract 64 88) blocks
  return ⟨reg,blocks,leaves⟩

def Store.index (store : Store) (seed : ByteArray) : Except String (Fin 8) := do
  let r := store.reg
  let id := PousVerifier.Challenge.auditId seed (Poub.zeros 32) 0
  let key := PousVerifier.Challenge.auditKey seed id (Poub.zeros 32) r.root r.salt
  let some j := PousVerifier.Challenge.index key r.blocks 0 | throw "memory request"
  if h : j < 8 then return ⟨j,h⟩ else throw "memory index"

def Store.probe (store : Store) (j : Fin 8) (s : Bits 512) (position : Bool) : Bool :=
  let x : ∀ p, P2Store.input p
    | prover => (store.blocks,store.leaves,Poub.zeros Poub.SALT_BYTES)
    | attester 0 => (store.reg,j,s,fun _ => position)
    | verifier | attester (_+1) => ()
  let a := P2Store.protocol (O := fun _ => Unit)
  a.run x (a.order.assign (fun _ => ()) (fun _ => false))
