module

public import security.Definitions.Goals
public import security.Definitions.Finite

/-! Task hardness and joint success. For a probability claim use a nonempty finite
experiment and a positive denominator. Repeated draws encode weights.
The verifier and prover are chosen before the draw. Their interaction supplies
the verdict and the private answer. Only the verdict is public. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Task
variable {X Y R C : Type}

/-- Compare with one strategy across all inputs. The caller specializes
    'fits' to a concrete model, baseline, input ports and budget. -/
def Hard (xs : List X) (fits : (X → Y) → Prop) (Q : X → Y → Prop)
    (num den : Nat) : Prop :=
  ∀ B, fits B → den * hits xs (fun x => Q x (B x)) ≤ num * xs.length

/-- The original experiment includes refusals. The answer must be obtained
    from the counted run by the observation rule specified by the model. -/
abbrev Joint (runs : List R) (x : R → X) (pass : R → Prop)
    (answer : R → Y) (Q : X → Y → Prop) (num den : Nat) : Prop :=
  Security.Sound pass (fun r => (x r, answer r)) (fun p => Q p.1 p.2)
    (fun event => den * hits runs event ≤ num * runs.length)

end Verity.Task
