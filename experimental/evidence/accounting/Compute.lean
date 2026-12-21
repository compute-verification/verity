import Exchange.Runtime
import Constructions.Accounting.Compute
open Verity Verity.PearlPlus PouwCommit

def main : IO Unit := do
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
    let w : Bits (8*size) := bitsOfBytes wire ∘ Fin.cast (by rw [h])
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
