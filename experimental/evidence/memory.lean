import security.Proofs.Accounting.Fixed
import evidence.Examples.Matrix.Period
open Verity Verity.Store

-- Cross-check the combined executable, including message routing and reports.
def demo (d kept : Data) : Bool :=
  let a := Exchange.build Exchange.Matrix.memoryAccounting
  let input := Exchange.Matrix.inputs d (fun _ => Vector.replicate 16 ⟨fun _ => false, fun _ => false⟩)
    kept onTime (fun _ => [])
  (a.simulate Exchange.parties input (fun _ _ => none)).toOption.any fun r => r.verdict == some true

#eval show IO Unit from do
  let retained := expand (selected data)
  unless demo data retained do throw (IO.userError "five-byte projection failed")
  let mut required := []
  for i in List.finRange 8 do
    let changed := fun j k => if i == j && k == 0 then !(retained j k) else retained j k
    unless demo data changed do required := required ++ [i.val]
  unless required == [1,4,5,6,7] do throw (IO.userError s!"unexpected addresses {required}")
  IO.println s!"Combined fixed memory checks passed with five bytes. Changes rejected at {required}."
