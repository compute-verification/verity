import Proofs.Constructions.Pouw.Tiles
import Properties.Pouw.PearlPlus.Witnesses
import security.Properties.Execution

/-!
# PoUW, a test instance under the check, and the hypotheses of the bound together

The test instance's run (`testRun`: one pass, one call, one tile, k = 128, one sample) is accepted by the deployed check,
by evaluation (`#guard`); the kernel's proof of the same accept is `Properties.Pouw.PearlPlus.acceptMeans_drawn`. A test
instance credits nothing. Its manifest is a constant whose coins are the deployed challenger's own two, so it is no run
of the graph, whose first challenge gives the salt coin alone. An accepted run of the graph with positive credit, from a
first challenge the prover does not choose, is the honest prover's `Prove.played`, evaluated by the compiled
`pearl-prove`.
-/

set_option autoImplicit false

namespace Verity.Constructions.Pouw.Example

open Rounds
open Properties.Pouw.PearlPlus PouwVerifier.PearlPlus

-- The deployed check accepts the test instance's run, at one pass of one call, crediting 0.
#guard (plan testRun).toOption.map (fun pl => pl.passes.map (·.records.length)) == some [1]
#guard (check testRun testOpener).work.map (·.credited) == some 0

/-- **The hypotheses of `sound_credit_of_ticketFirst` hold together** of any accepted run of one pass of one call, such
as the one above: taken alone it is a prover's whole set of runs, and its one fixed operand is one. -/
theorem sound_hypotheses {B : Boundary} {P : Params} {select : Message → Option Declaration}
    (r₀ : AcceptedRun B P select) {p : Pass}
    {u : UnitRecord} (hp : r₀.passes = [p]) (hu : p.records = [u]) :
    TicketFirst (· = r₀) ∧ (· = r₀) r₀ ∧ OneOperand r₀.passes := by
  refine ⟨fun r r' hr hr' => by subst hr hr'; exact ⟨rfl, rfl, rfl⟩, rfl, ?_⟩
  rw [hp]
  intro p₁ h₁ p₂ h₂ r₁ hr₁ r₂ hr₂ _
  obtain rfl := List.mem_singleton.1 h₁
  obtain rfl := List.mem_singleton.1 h₂
  rw [hu] at hr₁ hr₂
  obtain rfl := List.mem_singleton.1 hr₁
  obtain rfl := List.mem_singleton.1 hr₂
  exact ⟨rfl, rfl⟩

end Verity.Constructions.Pouw.Example
