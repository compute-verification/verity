import evidence.Proofs.Accounting.Fixed
import evidence.Examples.Rounds.Period
open Verity.Store
open Rounds Rounds.Examples.Matrix

-- The attester has the full store. P answers both probes and computes
-- both sketches from just the retained bytes. Only one sketch is opened.
private def supply (a : Audit) (kept : Data) : Provider Input (Except String) :=
  fun {_ _} request => match request with
    | .witness => pure (some kept)
    | .stored => pure (some a.registered)
    | .address i => pure (some (List.ofFn (a.addressChallenge i)))
    | .read i => pure (some (onTime.elapsed i))
    | .seed => pure (some (List.ofFn a.seed))
    | .position => pure (some a.position)
    | .pass => pure (some (onTime.released,onTime.boundary,onTime.receiptTime))
    | _ => throw "unexpected memory request"

#eval show IO Unit from do
  let d := Verity.Store.data
  -- Hold the declaration fixed while varying only the prover's retained bytes.
  let declaration : Protocol (Local Input) (Fin 0) Unit :=
    .step (.atParty "V" .none (fun _ _ => some (roots d))) #v[] (.ret fun _ => 0)
  let .ok probes := memory | throw (IO.userError "memory composition")
  let .ok g := lower ((probes.rewire fun _ => .inr ()).comp declaration.withInput)
    | throw (IO.userError "memory schedule")
  let run := fun kept => IO.ofExcept (g.results (supply (audit d) kept))
  let retained := expand (selected d)
  unless (← run retained) == [some [true]] do throw (IO.userError "five-byte projection failed")
  let mut required := []
  for i in List.finRange 8 do
    let changed := fun j k => if i == j && k == 0 then !(retained j k) else retained j k
    let [some [ok]] ← run changed | throw (IO.userError "missing memory verdict")
    unless ok do required := required ++ [i.val]
  unless required == [1,4,5,6,7] do throw (IO.userError s!"unexpected addresses {required}")
  IO.println s!"Fixed PoUS and PoUB passed with five retained bytes. Changes rejected at {required}."
