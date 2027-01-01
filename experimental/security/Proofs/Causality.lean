module

public import security.Definitions.Causality
public import security.Definitions.Protocols.Commitment
public import security.Definitions.Goals
public import security.Proofs.Finite

@[expose] public section

namespace Verity
variable {Ω H X Y : Type}

variable {past : Ω → H} {x : Ω → X} {y : Ω → Y}

/-- A fixed message can determine a value through a binding relation.
    For computational binding the application needs a separate error event. -/
theorem Determines.bound (a : past ⟶[∞,0] x) (opens : X → Y → Prop)
    (unique : Commitment.Binding opens)
    (valid : ∀ w, opens (x w) (y w)) : past ⟶[∞,0] y := by
  intro u v same
  exact unique _ _ _ (valid u) (by rw [a same]; exact valid v)

end Verity

namespace Verity.Accounting
variable {W A : Type} {E : W → Prop}

/-- Passing through a fixed function cannot increase the number of alternatives. -/
theorem possibilities.determines {K : Type} [Nonempty A] {seen : W → K} {out : W → A} {n : Nat}
    (h : possibilities E seen n)
    (fixed : ∀ u v, E u → E v → seen u = seen v → out u = out v) :
    possibilities E out n := by
  have localRule : (fun w : {w // E w} => seen w.val) ⟶[∞,0] (fun w => out w.val) :=
    fun u v => fixed _ _ u.property v.property
  obtain ⟨read,eq⟩ := localRule.factor
  exact h.map read (fun w ok => eq ⟨w,ok⟩)

end Verity.Accounting
