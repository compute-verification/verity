import security.Definitions.Complexity
import security.Definitions.Goals
import security.Proofs.Finite

namespace Verity.Security
variable {Ω H X Y : Type}

variable {past : Ω → H} {x : Ω → X} {y : Ω → Y}

theorem FixedBy.trans (a : FixedBy past x) (b : FixedBy x y) : FixedBy past y :=
  fun _ _ same => b (a same)

theorem FixedBy.map (a : FixedBy past x) (f : X → Y) : FixedBy past (fun w => f (x w)) :=
  fun _ _ same => congrArg f (a same)

/-- This is a mathematical factorization on reachable histories.
    It makes no claim that the function is cheap or computable. -/
theorem FixedBy.factor [Nonempty X] (a : FixedBy past x) :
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
theorem FixedBy.bound (a : FixedBy past x) (opens : X → Y → Prop)
    (unique : ∀ m u v, opens m u → opens m v → u = v)
    (valid : ∀ w, opens (x w) (y w)) : FixedBy past y := by
  intro u v same
  exact unique _ _ _ (valid u) (by rw [a same]; exact valid v)

end Verity.Security
