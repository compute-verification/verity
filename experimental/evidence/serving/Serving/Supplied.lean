module

public import constructions.examples.ReadAndMultiply

/-! Write one of the constructions' own programs, for the frontend to include in a serving program.
    Usage: `serving-supplied read|product K N FILE`. A read's block and a product's right operand have K rows and N
    columns. A product's left operand is one row. -/
public section
set_option autoImplicit false
open Verity.Circuit Constructions

def supplied (kind : String) (k n : Nat) : Option ByteArray :=
  match kind with
  | "read" => some (ForcedReads.respond (Examples.ModularRead.decode (k := k) (n := n)) Examples.ModularRead.digest).serialize
  | "product" => some (PearlPlus.Modular.product (m := 1) (k := k) (n := n)).serialize
  | _ => none

def main (args : List String) : IO UInt32 := do
  let [kind, k, n, file] := args | throw (.userError "usage: serving-supplied read|product K N FILE")
  let some bytes := supplied kind k.toNat! n.toNat! | throw (.userError s!"no program {kind}")
  IO.FS.writeBinFile file bytes
  return 0
