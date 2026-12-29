import Proofs.Constructions.PearlPlus.TicketProver
import security.Proofs.Protocols.Indexed

/-!
# PoUW, the prover's turns in a run of the graph

Core's interpreter numbers each party's turns in order (`Rounds.Execution.play_indexed`), so in the log of `play` the
ticket's turn is the prover's turn 0 and the openings' its turn 1.
-/

set_option autoImplicit false

namespace Verity.Constructions.PearlPlus

open Rounds Rounds.Execution

variable {I : Inputs}

/-- In an indexed log of Pearl+'s five turns, the ticket's turn is the prover's first and the openings' its second. -/
theorem turns_of_indexed {p v : Party} (hv : v ≠ p) {h : Log} (ok : Rounds.Execution.Indexed h) (t : Transcript)
    (i : Fin 5 → ℕ) (e : h = t.log p v i) : i 1 = 0 ∧ i 3 = 1 := by
  subst e
  have hvp : (v == p) = false := beq_eq_false_iff_ne.mpr hv
  have h1 := ok 1 (i 1) p _ _ rfl
  have h3 := ok 3 (i 3) p _ _ rfl
  simp [Transcript.log, nextTurn, hvp] at h1 h3
  exact ⟨h1, h3⟩

end Verity.Constructions.PearlPlus
