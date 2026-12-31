module

public import security.Proofs.Accounting.Declared
public import security.Proofs.Training.Export

@[expose] public section

set_option autoImplicit false
namespace Verity.Learning
open Accounting Replay
variable {Op : Nat → Type} {C : CircuitDescription Op} {L : Type}
  {d c k n r : Nat} {E : Data d → Prop}

variable (p : Placement C L) (devices : L → Prop) (ticks : Std.Rco Nat)
    (eval : ∀ {i}, Op i → Bits i → Bool) (x : Data d → C.Trace)
    (split : separate E (fun w => inputs C (C.evaluate eval (x w))))
    (D : CircuitDescription Op) (provided : Data d → D.Trace)
    (reg : D.Gate → Bool) (blockOf : D.Gate → Fin n)
    (ok : D.policy reg blockOf c k = true)
    (prior : possibilities E (fun w => fun i : {g // D.computed g = false ∧ reg g = true} =>
      provided w i.val) (2^r))
    (credit : List D.Gate) (ops : ∀ i ∈ credit, D.computed i = true)
    (supply : Matches E (fun w => C.evaluate eval (x w)) (fun w => D.evaluate eval (provided w))
      (p.block devices ticks) (· ∈ credit))
    (different : DistinctOn E (fun w => D.evaluate eval (provided w)) credit)
    (out : Fin d → Fin C.outputCount)

include split ok prior ops supply different in
/-- Fixed declaration and nomination throughout the experiment E.
    Each counted operation in D must have a single source in the actual
    circuit C, and distinguishability prevents reusing one source twice. -/
theorem export_bound :
    let g := C.computedGates.length - credit.length
    hits (worlds d) (fun w => E w ∧
      learned w (predict ((C.evaluate eval (x w) ∘ C.output) ∘ out))) ≤
      2^d * 2^((d+g+(r+k*n))/2) := by
  have cap := declared D eval E provided reg blockOf ok prior
    (fun i : {g // g ∈ credit} => i.val) (fun i => ops i.val i.property)
  have small := (compute C (p.block devices ticks) (fun _ h => h.1) eval x E (fun w => D.evaluate eval (provided w)) credit supply different).2
  exact work cap small split out

/-- The prediction function when all exported operations lie in the selected block.
    This reads only the selected outputs. -/
def read (S : C.Gate → Prop) (out : Fin d → Fin C.outputCount)
    (here : ∀ i, S (C.output (out i)))
    (values : {g // S g} → Bool) :=
  predict fun i => values ⟨C.output (out i),here i⟩

end Verity.Learning
