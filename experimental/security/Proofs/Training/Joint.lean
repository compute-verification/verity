module

public import security.Proofs.Training.Task
public import security.Definitions.Task

@[expose] public section

set_option autoImplicit false
namespace Verity.Learning

/-- Apply the count-based exclusion theorem to a joint success rate.
The task input may be just one part of a draw that includes verifier coins. -/
theorem exclusion_of_joint {W X M : Type} {ws : List W} {input : W → X}
    {accept : W → Prop} {Q : X → M → Prop} {out : W → M}
    {within : Prop} {num den required refusals : Nat}
    (sound : within → Task.Joint ws input accept out Q num den)
    (reliable : hits ws (fun w => ¬accept w) ≤ refusals)
    (gap : num * ws.length + den * refusals < den * required) :
    ¬prohibited ws (fun w => Q (input w)) required within out := by
  intro learner
  let n := hits ws (fun w => accept w ∧ Q (input w) (out w))
  have bound : den * n ≤ num * ws.length := sound learner.1
  have margin : n + refusals < required := by
    apply Nat.lt_of_mul_lt_mul_left (a := den)
    rw [Nat.mul_add]
    exact Nat.lt_of_le_of_lt (Nat.add_le_add_right bound _) gap
  exact exclusion accept (fun _ => Nat.le_refl n) reliable margin learner

end Verity.Learning
