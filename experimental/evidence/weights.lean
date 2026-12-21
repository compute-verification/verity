import security.Proofs.Examples.WeightCircuit
import verity.circuits.Codec

open Lean Verity Verity.Binary Verity.Example.Weights

private def code : ∀ {n}, Op n → Nat
  | _, .mul => 1
  | _, .add => 2

private def exampleData := Json.mkObj [
  ("inputs",toJson ["theta","x","a"]),
  ("circuit",actual.encodeJson code),
  ("macs",toJson ((List.finRange 2).map fun i =>
    Json.mkObj [("weight",toJson (List.ofFn (Fin.val ∘ weight i))),
                ("gates",toJson ((cost i).map Fin.val))])),
  ("traces",toJson (([false,true].flatMap fun a => [false,true].flatMap fun b => [false,true].map fun c => (a,b,c)).map
    fun w => List.ofFn (τ w)))]

#eval IO.println exampleData.compress
