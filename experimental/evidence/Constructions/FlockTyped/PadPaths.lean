import evidence.Constructions.FlockTyped.Hash
import Proofs.Constructions.FlockTyped.Example.MaskedRun

/-! Check pad openings without running the front of either repetition.
The verifier gets the root, the requested addresses and the replies. -/
open Constructions.Common Constructions.FlockTyped Constructions.FlockTyped.Deployed
open FlockTest.Hash
open Flock (F128)
local instance : Zero F128 := ⟨F128.zero⟩

def main : IO Unit := do
  let S := constraints Example.toy Example.statement 25
  let k := innerDepth (padCount S)
  let some check := FlockTest.reload (Merkle.checkProgram (Hm96.leaf Hm96.parameters 4) FlockTest.Hash.node
    (Word64.equal 8) 0 k) | throw (.userError "cannot reload the pad verifier")
  let p := (Example.pads (padCount S) 1536 4000).pads
  let some scalar := FlockTest.reload (Hm96.shortLeaf Hm96.parameters) | throw (.userError "cannot reload the scalar verifier")
  let tau := Example.coin 4000 0
  let x := Flock.Zk.TAU_TAG ++ tau.toBytes
  let out ← traced scalar (Sum.elim (Hm96.big (Flock.Sha512.padOnto x x.size)) (Hm96.big (saltOf p.tauSalt)))
  unless Sha512.unpack out == hmTau (packing.bit tau) p.tauSalt do throw (.userError "wrong scalar commitment")
  let (cap,answer) := IOP.compilePads hmNode hmLeaf packing innerPoint {p with h := closePads S p.h}
  let [root] := cap | throw (.userError "expected one pads root")
  let last := 2^k - 1
  let js := [last,0,last,1]
  let replies := answer js
  unless replies.length == js.length do throw (.userError "missing pad columns")
  for (i,((u,v),salt,path)) in js.zip replies do
    let row := [packing.bit u,packing.bit v]
    let data := bytes row
    let s := saltOf salt
    let verify := verifyPath check i [root] data
    unless opens hmNode hmLeaf 1536 [root] 0 k 2 i row salt path && verify s path do
      throw (.userError "honest pad opening rejected")
    let extra := ByteArray.empty.push 0
    if verify s path.tail || verify s (root :: path) || verify s (path.map (· ++ extra)) ||
        verify (s ++ extra) path || verify (s.set! 0 (s.get! 0 ^^^ 1)) path ||
        verifyPath check (i + 2^k) cap data s path then
      throw (.userError "invalid pad opening accepted")
  IO.println s!"{js.length} pad openings at depth {k} passed, including a repeat. Six mutations per opening rejected."
