import Exchange.Runtime
import Constructions.Accounting.Network
open Verity NetworkVerifier Verity.Link

private def exchange (target actual : ByteArray) : Bool :=
  if h : actual.size = 64 then
    let msg : Bits 512 := bitsOfBytes actual ∘ Fin.cast (by rw [h])
    let I := Exchange.roles Unit ByteArray Unit (Bits 512)
    let proof := Exchange.build (Link.certificate (I := I) id id)
    let x := Exchange.assign () target () msg
    (proof.simulate Exchange.parties (fun i _ => x i) (fun _ _ => none)).toOption.any
      fun r => r.verdict == some true
  else false

def main : IO Unit := do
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
