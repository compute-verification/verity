import Constructions.Run

namespace Verity.Matrix
open Party Accounting Security
variable (child : Child)

/-- The prover can use arbitrary sending functions. Hold those functions
    and the work salt fixed before the two sample bits. The remaining
    observations and proof challenges can vary with the sample. -/
abbrev Send := ∀ p, (system child).order.Sends Obs p
abbrev Later := (child.order.Tape Obs × (Store.checks (Net := Net)).order.Tape Obs) × Net

def trial (send : Send child) (salt : Bits 8) (i : Fin 4) (later : Later child) :
    Transcript child :=
  let order := (system child).order
  order.visible verifier (order.play send ((salt,(),sampleBits i),later))

def fixed (send : Send child) (salt : Bits 8) : Declaration :=
  ⟨salt,((send prover).1.2 salt |>.1 rfl ()).get⟩

theorem derived (send : Send child) (salt : Bits 8) (i : Fin 4) (later : Later child) :
    request child (trial child send salt i later) = ⟨fixed child send salt,i⟩ := by
  exact congrArg (Request.mk (fixed child send salt)) (sampledIndex i)

variable {H : Type}

/-- Count all four continuations after each prior history. Success on an
    incorrect declaration has rate at most one half, even when later sends
    and observations depend on both sampled tiles. -/
theorem two_of_four (sound : proves child) (histories : List H) (reg : H → Registration)
    (send : H → Send child) (salt : H → Bits 8) (later : H → Fin 4 → Later child) :
    let one := fun w : H × Fin 4 => (system child).verify (reg w.1,())
      (trial child (send w.1) (salt w.1) w.2 (later w.1 w.2)) = true
    let incorrect := fun h => M (fixed child (send h) (salt h))
    atMost histories (List.finRange 4) (histories.length * 2)
      (fun w => one w ∧ ∃ t, incorrect w.1 t) := by
  intro one incorrect
  refine sampling histories (List.finRange 4) (fun w => incorrect w.1) one
    (fun w bad => ∀ j, ¬bad (pair w.2 j)) 2
    (fun _ _ eq => congrArg incorrect eq) ?_ (fun _ => pair_rate)
  intro w ok
  have h := (checked child sound (reg w.1)
    (trial child (send w.1) (salt w.1) w.2 (later w.1 w.2)) ok).2.2.1
  rw [derived] at h
  exact h

end Verity.Matrix
