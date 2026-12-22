import evidence.legacy.Examples.Matrix.Period
import evidence.Examples.Matrix.Run

namespace Verity.Matrix.Example
open Accounting

def data : Store.Data := fun i => bits (UInt8.ofNat (i.val+1))

def flip {n : Nat} (x : Bits n) : Bits n := fun i => if i.val == 0 then !x i else x i

def change (w : Private) (gate : Gate) : Private := fun salt =>
  let rows := w salt
  rows.set gate.val {rows.get gate with value := flip (rows.get gate).value} gate.isLt

def changed (i : Fin 8) : Store.Data := fun j => if i == j then flip (data j) else data j

private def verify (label : String) (ok : Bool) : IO Unit := do
  unless ok do throw (IO.userError label)

abbrev Trial := Store.Data → Bits 8 → Fin 4 → Bool → Private → Store.Data → Store.Clocks → Net → Bool

def exercise (label : String) (trial : Trial) : IO Unit := do
  let play := trial data
  let honest := compute data
  let samples := List.finRange 4
  for seed in [(0 : UInt8),173] do
    let salt := bits seed
    let observe := fun w => Link.expected (k := 16) (declare salt w).get
    let good := observe honest
    for coin in [false,true] do
      for i in samples do
        verify "honest" (play salt i coin honest data Store.onTime good)
      for t in samples do
        let want := samples.map fun i => pair i 0 != t && pair i 1 != t
        for g in [raw t,result t] do
          let altered := change honest g
          let grid := observe altered
          let outcomes := samples.map fun i => play salt i coin altered data Store.onTime grid
          verify "incorrect tile" (outcomes == want && outcomes.count true == 2)
    let test := play salt 0 false
    let payload := (declare salt honest).get
    let altered := change honest (result 2)
    verify "unsampled alteration" (test altered data Store.onTime (observe altered))
    verify "stale frames" (!test altered data Store.onTime good)
    verify "late frame" (!test honest data Store.onTime (Link.late payload))
    verify "overflow" (!test honest data Store.onTime (Link.overflow payload))
    verify "missing" (!test honest data Store.onTime (fun _ => []))
    verify "delayed read" (!test honest data Store.lateRead good)
    verify "late receipt" (!test honest data Store.lateReceipt good)
    verify "storage only" (!test honest (changed 1) Store.onTime good)
    verify "bandwidth only" (!test honest (changed 5) Store.onTime good)
    verify "unsampled byte" (test honest (changed 2) Store.onTime good)
    let other := compute (changed 4)
    verify "consistent B" (trial (changed 4) salt 0 false other (changed 4)
      Store.onTime (observe other))
    verify "different B" (!test other data Store.onTime (observe other))
    let s : Request := ⟨⟨salt,payload⟩,0⟩
    let a := (answer s (honest salt)).get
    verify "honest opening" (relation s a)
    verify "inconsistent opening" (!relation s (flip a))
  IO.println s!"{label} passed 16 honest runs, 128 single-tile changes, and 28 controls"

end Verity.Matrix.Example

open Verity.Matrix

def main : IO Unit := do
  let wrapped ← IO.ofExcept Exchange.Matrix.recursive
  Example.exercise "exchange direct" (Exchange.Matrix.runWith Exchange.Matrix.direct)
  Example.exercise "exchange recursive" (Exchange.Matrix.runWith wrapped)
