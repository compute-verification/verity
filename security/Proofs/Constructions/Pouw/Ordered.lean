import Proofs.Constructions.Pouw.Strategy
import security.Proofs.Protocols.Indexed

/-!
# PoUW, a run of the graph against a strategy is one of the strategy's runs

Core's interpreter numbers each party's turns in order (`Rounds.Execution.play_indexed`), so in the log of `play` the
ticket's turn is the prover's turn 0 and the openings' its turn 1: `Strategy.runs_of_ordered`'s premise holds of `play`.
-/

set_option autoImplicit false

namespace Verity.Constructions.Pouw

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

/-- In an indexed log of Pearl+'s five turns, the ticket's turn is the prover's first and the openings' is not. -/
theorem ordered_of_indexed {p v : Party} (hv : v ≠ p) {h : Log} (ok : Rounds.Execution.Indexed h) (t : Transcript) (i : Fin 5 → ℕ)
    (e : h = t.log p v i) : i 1 = 0 ∧ i 3 ≠ 0 := by
  subst e
  have hvp : (v == p) = false := beq_eq_false_iff_ne.mpr hv
  have h1 := ok 1 (i 1) p _ _ rfl
  have h3 := ok 3 (i 3) p _ _ rfl
  simp [Transcript.log, nextTurn, hvp] at h1 h3
  exact ⟨h1, by omega⟩

namespace Strategy

variable {B : Boundary} {P : Params} {select : Message → Option Declaration} (σ : Strategy) (d salt : Message)

/-- **An accepted run of the graph against a strategy, as Core's interpreter plays it, is one of its runs.** -/
theorem runs_of_play {X : Type} {p v : Party} {witness : I p X} {saltIn sampleIn : I v Message × ℕ}
    {commit : X → Message → Option Message} {open_ : X → Message → Message → Option Message}
    {input : ℕ → Provider I Id} {sample : Message} (hv : v ≠ p) (hs : ∀ j, input j saltIn.1 = some salt)
    (hc : ∀ j, input j sampleIn.1 = some sample)
    (yes : ((play (σ.answers d salt p input sample) (pearl B P select p v witness saltIn sampleIn commit open_)
      fun _ => some d).run []).1 () = some [true]) :
    ∃ r : AcceptedRun B P select, σ.runs d salt r ∧ r.transcript.sample = sample :=
  σ.runs_of_ordered d salt hv hs hc (played _ _ _) yes fun t i e =>
    ordered_of_indexed hv (play_indexed (σ.answers d salt p input sample)
      (pearl B P select p v witness saltIn sampleIn commit open_) fun _ => some d) t i e

end Strategy

end Verity.Constructions.Pouw
