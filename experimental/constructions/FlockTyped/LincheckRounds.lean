module

public import constructions.FlockTyped.LincheckRound

/-! The round loop computes the same folded tables and verifier claim
as the mathematical lincheck, at every public depth. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Linear
open Verity.Circuit Arithmetic
open Shape (axis)

theorem width_eq (n : Nat) : width n = 64 * 2^n := by
  induction n with
  | zero => rfl
  | succ n ih => rw [width, ih, Nat.pow_succ, ← Nat.mul_assoc, Nat.mul_two]

variable {E : Type}

def input (n : Nat) (c z : Nat → E) (claim : E) (r : Fin n → E) : (Inputs n).Pos → E :=
  Sum.elim (tables (width n) c z) (Sum.elim (scalar claim) r)

theorem split_eq (n : Nat) (r : Fin (n+1) → E) :
    r ∘ (Wiring.ofFn (I := axis (n+1)) (O := Scalar.sum (axis n))
      (Sum.elim (fun _ => 0) Fin.succ)).get =
    Sum.elim (scalar (r 0)) (fun i => r i.succ) := by
  funext i
  cases i <;> simp [scalar]

variable [Zero E] [Add E] [Mul E]

theorem step_eq (n : Nat) (c z : Nat → E) (claim : E) (r : Fin (n+1) → E) :
    run (rounds (n+1)) (input (n+1) c z claim r) =
    run (rounds n) (input n (halveHigh (width n) (r 0) c) (halveHigh (width n) (r 0) z)
      (update claim (lincheckMessage (width n) c z) (r 0)) (fun i => r i.succ)) := by
  rw [rounds]
  simp only [input, split, run, Program.run_let, Program.run_ret, Program.feed, Inputs, width]
  simp -index only [← run.eq_def, Wiring.get_append, Wiring.get_left_eq, Wiring.get_right_eq, Wiring.get_id_eq, Function.comp_id, assoc,
    Sum.comp_elim, Sum.elim_comp_inl, Sum.elim_comp_inr, split_eq]
  erw [round_eq (width n) c z claim (r 0)]
  simp only [Sum.elim_comp_inl, Sum.elim_comp_inr]

theorem rounds_eq (n : Nat) (c z : Nat → E) (claim : E) (r : Fin n → E) :
    run (rounds n) (input n c z claim r) =
      Sum.elim (tables 64 (lincheckFold n r c) (lincheckFold n r z))
        (scalar (lincheckRounds r claim (lincheckMessages n r c z))) := by
  induction n generalizing c z claim with
  | zero =>
    rw [rounds]
    simp only [input, run, Program.run_ret, Program.feed, Inputs, width]
    simp -index only [Wiring.get_append, Wiring.get_left_eq, Wiring.get_right_eq, Wiring.get_id_eq, Function.comp_id, assoc,
      Sum.comp_elim, Sum.elim_comp_inl, Sum.elim_comp_inr]
    rfl
  | succ n ih =>
    rw [step_eq, ih, width_eq]
    unfold lincheckRounds
    rw [moveRounds_succ]
    rfl

end Constructions.FlockTyped.Linear
