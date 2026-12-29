module

public import security.Definitions.Transfer
public import security.Proofs.InputComplexity.Search

/-! The framed fixed-program model has a different input convention.
A lower bound for that model can be used when the implementations being
compared admit realizations at the (possibly larger) framed budgets. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer
open Verity Program InputComplexity
variable {A D : Type} {r : Nat} {xs : List A} {data : A → D → Bool}
  {b cost : Cost} {num den : Nat} {Q : A → Bits r → Prop}
  {F : Description} {ports : A → List Word}

/-- The executable comparison class is precisely the one measured by
    calibration. One choice of advice must work across task inputs.
    An absent or over-budget result never scores. -/
theorem hard_iff_profile {goal : A → Word → Prop} :
    Task.Hard xs (fun B => ∃ z, B = fun x => runWithin F cost z (ports x))
      (fun x o => ∃ u, o = some u ∧ goal x u.output) num den ↔
    ∀ t, profile F xs ports goal t cost → den*t ≤ num*xs.length := by
  constructor
  · rintro hard t ⟨z,enough⟩
    refine Nat.le_trans (Nat.mul_le_mul_left _ (Nat.le_trans enough (hits.mono xs ?_)))
      (hard _ ⟨z,rfl⟩)
    rintro x ⟨u,run,le,ok⟩
    exact ⟨u,runWithin_iff.mpr ⟨run,le⟩,ok⟩
  · rintro bound _ ⟨z,rfl⟩
    apply bound
    refine ⟨z,hits.mono xs ?_⟩
    rintro x ⟨u,some,ok⟩
    obtain ⟨run,le⟩ := runWithin_iff.mp some
    exact ⟨u,run,le,ok⟩

/-- Apply a program bound to the static class when one advice vector per
strategy realizes it on all inputs within the stated budgets. -/
theorem hard_of_profile
    (realize : ∀ B : A → Bits r, Within data B b →
      ∃ z, ∀ x, ∃ u, Run F z (ports x) u ∧ u.cost.fits cost ∧ u.output = List.ofFn (B x))
    (hard : ∀ t, profile F xs ports
      (fun x y => ∃ a, y = List.ofFn a ∧ Q x a) t cost → den*t ≤ num*xs.length) :
    Task.Hard xs (Within data · b) Q num den := by
  intro B cheap
  obtain ⟨z,ok⟩ := realize B cheap
  apply hard
  refine ⟨z,hits.mono xs ?_⟩
  intro x hx
  obtain ⟨u,run,le,eq⟩ := ok x
  exact ⟨u,run,le,B x,eq,hx⟩

/-- The same budget cannot generally be reused. If all the raw bits
are supplied rather than only the wires actually used, the framed
execution already pays for the whole input, even for a constant output. -/
theorem input_floor {x : A} (large : cost.kTot < bits (ports x)) :
    ¬∃ z u, Run F z (ports x) u ∧ u.cost.fits cost := by
  rintro ⟨z,u,run,ok⟩
  have spend := run.supplied
  have le := ok.2.2.2
  omega

end Verity.Transfer
