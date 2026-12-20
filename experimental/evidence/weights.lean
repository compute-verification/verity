import Examples.WeightCircuit
import Lean.Data.Json

/- One interchange example. This is a projection of a checked circuit,
   independent of pretty-printed names or a production wire format. -/
open Lean Verity Verity.Binary Verity.Example.Weights

private def opName {n : Nat} : Op n → String
  | .mul => "and"
  | .add => "xor"

private def row (g : actual.Gate) : Json :=
  let op := match actual.gate g with
    | .input => "input"
    | .apply op _ => opName op
  Json.mkObj [("op",toJson op),("sources",toJson ((actual.sources g).map Fin.val))]

private def exampleData := Json.mkObj [
  ("inputs",toJson ["theta","x","a"]),
  ("gates",toJson ((List.finRange actual.size).map row)),
  ("outputs",toJson (List.ofFn (Fin.val ∘ actual.output))),
  ("macs",toJson ((List.finRange 2).map fun i =>
    Json.mkObj [("weight",toJson (List.ofFn (Fin.val ∘ weight i))),
                ("gates",toJson ((cost i).map Fin.val))])),
  ("traces",toJson (([false,true].flatMap fun a => [false,true].flatMap fun b => [false,true].map fun c => (a,b,c)).map
    fun w => List.ofFn (τ w)))]

#eval IO.println exampleData.compress
