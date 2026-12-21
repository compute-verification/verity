import Audit
import Evaluate.Act

/- Trivial proof system — testing only. The verifier sees the sampled
   values and re-executes the computation. Never use for privacy. -/
namespace Joint.Trivial
open Verity

private def word (b : ByteArray) (j : Nat) : Nat :=
  b[2*j]!.toNat + 256*b[2*j+1]!.toNat

/-- The two NeoX rotations share the four inputs at each pair of positions. -/
def rotation (x cs out : ByteArray) : Bool :=
  x.size == 128 && cs.size == 128 && out.size == 128 &&
  (List.range 32).all fun j =>
    let a := word x j
    let b := word x (32+j)
    let c := word cs j
    let s := word cs (32+j)
    word out j == Evaluate.Act.ropeOut a b c s &&
      word out (32+j) == Evaluate.Act.ropeOutAdd a b c s

abbrev disclosed := 16*3*320

def directCheck (body : ByteArray) (heads : Heads)
    (data : ByteArray) : Bool := Id.run do
  unless data.size == disclosed do return false
  for i in List.finRange 16 do
    let start := fun p => 320*(3*i.val+p)
    let value := fun p => data.extract (start p) (start p+128)
    for p in List.finRange 3 do
      let r := Example.RoPE.row (heads i) p
      let blind := data.extract (start p.val+128) (start p.val+320)
      unless _root_.Rows.commit (value p.val) blind == some (_root_.Rows.original body r) do return false
    unless rotation (value 0) (value 1) (value 2) do return false
  return true

/-- Same SPOT request as plain Flock. This deliberately discloses the
    48 selected values and blinds, with one prover message. -/
def proof : Proof (Bits (8*disclosed)) :=
  (Parties.publish _ fun _ w => .pure w).conclude fun (w,st) =>
    directCheck st.body st.heads (bytesOfBits w)
end Joint.Trivial
