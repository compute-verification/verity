import security.Goals
import security.Finite
import Semantics.Protocol

namespace Verity.Security
variable {Ω H X Y : Type}

/-- Vary the run. Equal information so far forces equal values.
    The experiment specifies the information available at this point. -/
def FixedBy (past : Ω → H) (value : Ω → X) : Prop :=
  ∀ ⦃u v⦄, past u = past v → value u = value v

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

namespace Verity.Schedule
open Security
variable {Ω H : Type} {O : Inputs} {past : Ω → H}

/-- Cut a scheduled interaction after any completed subprotocol.
    No restriction on the continuation's tape. The send functions can
    be arbitrary, fixed across continuations of this experiment. -/
theorem before {a b : Schedule}
    (f : ∀ p, (a.seq b).Sends O p) (t : Ω → (a.seq b).Tape O)
    (early : FixedBy past (fun w => (t w).1)) :
    FixedBy past (fun w => ((a.seq b).play f (t w)).1) :=
  early.map (a.play fun p => (f p).1)

end Verity.Schedule
