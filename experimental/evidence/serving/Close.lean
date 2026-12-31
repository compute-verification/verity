module

public import verity.circuits.Program

/-! Hand a study program to Core's `execute` and `unroll`. They take numbered inputs and
    explicit outputs. Annotations are dropped, because recording a call lists its whole interface. -/
@[expose] public section
set_option autoImplicit false
namespace Verity.Serving
open Dataflow

/-- A program over single-output gates, before inputs and outputs are numbered. -/
abbrev Code (A : Nat → Type) (Tag : Type) := Dataflow.Program (Instruction A GatesOnly) Tag

variable {A : Nat → Type} {Tag I O : Type}

def lift : ∀ {X Y}, Instruction A GatesOnly X Y → Dataflow.Program (Instruction (Program.Node A) Program.Binding) Empty X Y
  | _, _, .action op => .prim (.action (.gate op))
  | _, _, .compute f => nomatch f

def emit : List O → Program.Code A O (Fin 0)
  | [] => .ret Fin.elim0
  | o :: os => .let (.prim (.action .output)) (fun _ => o) ((emit os).rewire Sum.inl)

def close [i : Numbering I] [o : Numbering O] (p : Code A Tag I O) : Program A i.size :=
  .let ((p.filterMapAnnotations fun _ => none).expand lift) i.index <|
  (emit (List.ofFn o.name)).rewire Sum.inr

end Verity.Serving
