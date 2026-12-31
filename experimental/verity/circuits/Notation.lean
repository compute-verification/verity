module

public import verity.Named
public import verity.circuits.Structured

public meta section
namespace Verity.Circuit.Program
open Lean

private def select : List Bool → MacroM Term
  | [] => `(Wiring.id _)
  | false::p => do `(Wiring.left _ $(← select p))
  | true::p => do `(Wiring.right _ $(← select p))

scoped macro "program " inputs:term:arg " do " steps:doSeq : term => do
  Dataflow.Named.programTerm select (← `(Wiring.append)) (← `(Program.let))
    (← `(Program.ret)) inputs steps

end Verity.Circuit.Program
