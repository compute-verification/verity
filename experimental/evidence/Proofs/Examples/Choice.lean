module

public import verity.circuits.Evaluation
public import evidence.Proofs.Training.Efficiency
public import security.Proofs.Examples.Boolean

/-! With two label pairs, one bit that can select between circuits
    achieves what one bit supplied to a fixed zero-gate circuit cannot.
    This uses the free separate preprocessing in the comparison problem. -/

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false
set_option autoImplicit false
namespace Verity.Example.Choice
open Accounting Learning Binary

private def choose (w : Trial 2) : Bits 1 := fun _ => w.2.1 1 ^^ w.2.2 0
private def answer (w : Trial 2) := weights w.2

private def wires : CircuitDescription Op where
  size := 2
  gate _ := .input
  outputCount := 2
  output i := i

private def localBits (i : Bits 1) (w : Data 2) : Bits 2 :=
  fun j => if j = 0 then w.1 0 ^^ w.1 1 ^^ i 0 else w.2 0 ^^ w.2 1 ^^ i 0

theorem choice_suffices (i : Bits 1) :
    reconstructible eval (fun w => True ∧ choose w = i) answer 0 0 := by
  intro s
  refine ⟨Fin 2,Unit,localBits i,fun _ _ => false,?_,?_,?_⟩
  · refine ⟨fun j => decide (j = 0),?_⟩
    intro j u v _ _ same
    by_cases h : j = 0 <;> simp [side,h] at same <;> simp [localBits,h,same]
  · exact ⟨[fun _ => false],by simp,fun _ _ => by simp⟩
  · refine ⟨wires,by decide,Sum.inl,id,?_⟩
    intro w hw
    apply funext
    intro (j : Fin 2)
    change wires.evaluate eval (localBits i w) j = weights w j
    refine Eq.trans (wires.evaluate_input eval (localBits i w) j rfl) ?_
    change localBits i w j = weights w j
    rw [← hw.2]
    match j with
    | ⟨0,_⟩ =>
      change (w.1 0 ^^ w.1 1 ^^ (w.1 1 ^^ w.2 0)) = (w.1 0 ^^ w.2 0)
      cases w.1 0 <;> cases w.1 1 <;> cases w.2 0 <;> rfl
    | ⟨1,_⟩ =>
      change (w.2 0 ^^ w.2 1 ^^ (w.1 1 ^^ w.2 0)) = (w.1 1 ^^ w.2 1)
      cases w.2 0 <;> cases w.2 1 <;> cases w.1 1 <;> rfl

theorem perfect (w : Trial 2) : learned w.2 (predict (answer w)) := exact_fit _

theorem data_bit_insufficient :
    ¬reconstructible eval (fun _ => True) answer 0 1 := by
  intro h
  have impossible : 2 ≤ 0 + 1 := by
    apply h.necessary
    rw [hits.count _ (fun _ => true) (fun w => iff_of_true ⟨trivial,perfect w⟩ rfl)]
    rw [List.countP_eq_length_filter,List.filter_eq_self.mpr (fun _ _ => rfl),trial_size]
    decide
  exact absurd impossible (by decide)

end Verity.Example.Choice
