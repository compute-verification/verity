module

public import constructions.Policy.Honest
public import constructions.Policy.Sound

/-! The hypotheses of `core` hold together at a declaration a run accepts: a chain of four gates in two
    blocks, whose one input is registered. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.Policy
open Verity Rounds Rounds.Execution

namespace Toy

/-- The declaration that registers the input and splits the chain into two blocks of two. -/
def split : Declared fun _ => Unit := (read [true, true]).get rfl

/-- The input names the one registered value, true; every other gate computes. -/
def ref (g : split.circuit.Gate) : Option Unit := if g.val = 0 then some () else none

end Toy

open Toy in
/-- **The hypotheses of `core` hold together**, and a run on the declaration is accepted, at limits that
    refuse another declaration of the same circuit: two gates a block and one fresh bit for two gates.
    `pinned`, Core's `Registered`, is a hypothesis still to be proved of a real run. -/
theorem satisfiable : accepts limits split = true ∧ (∀ g, 1 ≤ split.cost g) ∧ (∀ g, 1 ≤ split.width g) ∧
    (∀ g, split.registered g = (ref g).isSome) ∧
    Security.Registered (fun _ : Unit => true) ref (fun _ => true) ∧
    verdict limits [true, true] = some [true] ∧ verdict limits [true, false] = some [false] ∧
    (split.gates (1 : Fin 3)).length = 2 := by
  refine ⟨by decide +kernel, fun _ => Nat.le_refl _, fun _ => Nat.le_refl _, by decide +kernel, fun _ _ _ => rfl, by decide +kernel, by decide +kernel,
    by decide +kernel⟩

end Constructions.Policy
