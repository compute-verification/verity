module

public import Proofs.Constructions.PearlPlus.Refines

/-!
# PoUW, the library's draws in the deployed plan

`refines_reference`: in an accepted run of the deployed graph whose tickets hold weight, the deployed `check` accepts its
input and openings with the run's plan, and every tile the library draws at `deployed` is one that plan requests.
-/

@[expose] public section

set_option autoImplicit false

namespace Verity.Constructions.PearlPlus.Reference

open PouwCommit PouwVerifier.PearlPlus PouwVerifier.PearlPlus.Words Properties.Pouw.PearlPlus
open Verity.Constructions.PearlPlus.Refines
open _root_.Constructions

variable (width : ℕ) {B : Boundary} {P : Params} {select : Rounds.Message → Option Declaration}

/-- **The library's draws are requests of the deployed plan.** ONE execution, any prover; no assumption, on a run whose
tickets hold weight. The deployed `check` accepts the run's input and openings, its plan is the run's, and every tile the library's sample at `deployed` draws is at a place `slot` names, one the plan requests. -/
theorem refines_reference (r : AcceptedRun B P select) (declared : List (ℕ × ByteArray))
    (hW : ticketTotal (tickets r.passes) ≠ 0) :
    (check r.input r.opener).accept = true ∧ (check r.input r.opener).plan = some r.decoded.plan ∧
      ∀ u ∈ PearlPlus.picks (deployed width P.draws) (ticketOf declared r.passes)
        (code r.decoded.source), ∃ x, slot r.passes u = some x ∧ x ∈ r.decoded.plan.todo := by
  obtain ⟨pl, hplan, hq, -⟩ := acceptMeans r.input r.opener r.decoded.accept
  have same : pl = r.decoded.plan := by
    have e := hplan.symm.trans r.decoded.planned
    cases e
    rfl
  subst same
  exact ⟨r.decoded.accept, hq, drawn_of_run width r declared hW⟩

end Verity.Constructions.PearlPlus.Reference
