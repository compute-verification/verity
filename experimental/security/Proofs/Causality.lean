module

public import security.Definitions.Causality
public import security.Definitions.Protocols.Commitment
public import security.Definitions.Goals
public import security.Proofs.Finite

@[expose] public section

namespace Verity.Security
variable {Ω H X Y : Type}

variable {past : Ω → H} {x : Ω → X} {y : Ω → Y}

theorem FixedBy.trans (a : past ⟶[∞,0] x) (b : x ⟶[∞,0] y) : past ⟶[∞,0] y :=
  fun _ _ same => b (a same)

/-- Exact information sufficiency for deterministic decisions. This says
    nothing about cost, statistical approximation or the probability of
    the prefixes. The reverse direction uses an unrestricted equality test. -/
theorem FixedBy.iff_decisions {V : Type} (summary : Ω → H) (view : Ω → V) :
    FixedBy summary view ↔
      ∀ decideBit : Ω → Bool, FixedBy view decideBit → FixedBy summary decideBit := by
  constructor
  · exact fun h _ hd => h.trans hd
  · classical
    intro h u v eq
    let d := fun w => decide (view w = view u)
    have hd : FixedBy view d := by
      intro i j same
      simp only [d, same]
    have e : d u = d v := h d hd eq
    simpa [d, eq_comm] using e

theorem FixedBy.map (a : past ⟶[∞,0] x) (f : X → Y) : past ⟶[∞,0] (fun w => f (x w)) :=
  fun _ _ same => congrArg f (a same)

/-- This is a mathematical factorization on reachable histories.
    It makes no claim that the function is cheap or computable. -/
theorem FixedBy.factor [Nonempty X] (a : past ⟶[∞,0] x) :
    ∃ f : H → X, ∀ w, x w = f (past w) := by
  classical
  refine ⟨fun h => if e : ∃ w, past w = h then x e.choose else Classical.choice (inferInstance : Nonempty X), ?_⟩
  intro w
  have e : ∃ u, past u = past w := ⟨w,rfl⟩
  dsimp only
  rw [dite_eq_left e]
  exact a e.choose_spec.symm

/-- A fixed message can determine a value through a binding relation.
    For computational binding the application needs a separate error event. -/
theorem FixedBy.bound (a : past ⟶[∞,0] x) (opens : X → Y → Prop)
    (unique : Commitment.Binding opens)
    (valid : ∀ w, opens (x w) (y w)) : past ⟶[∞,0] y := by
  intro u v same
  exact unique _ _ _ (valid u) (by rw [a same]; exact valid v)

end Verity.Security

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
