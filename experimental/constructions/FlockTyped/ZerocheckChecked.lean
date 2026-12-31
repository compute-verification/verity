module

public import constructions.FlockTyped.ZerocheckRows

/-! At every depth, the low-bit-first exchange returns the folded values
to the prover and the updated claim to the verifier. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Zerocheck
open Verity.Circuit Arithmetic Linear
open Shape (axis prod)
variable {E : Type} [Zero E] [Add E] [Mul E] [OfNat E 1] [Inv E]

def state (n : Nat) (a b : Nat → E) (x r : Fin n → E) (s : E) : (State n).Pos → E :=
  Sum.elim (tables (2^n) a b) (Sum.elim (scalar 1) (Sum.elim x (Sum.elim (scalar s)
    fun (i,j) => draw (x i) (r i) j)))

omit [Zero E] [Mul E] in
theorem splitDraws {n : Nat} (x r : Fin (n+1) → E) : (fun (i,j) => draw (x i) (r i) j) ∘
    (Wiring.ofFn (I := Draws (n+1)) (O := Pair.sum (Pair.sum (Draws n)))
      (Sum.elim (fun j => (0,.inl j))
        (Sum.elim (fun j => (0,.inr j)) (fun (i,j) => (i.succ,j))))).get =
    Sum.elim (pair (x 0) (1+x 0)⁻¹) (Sum.elim (pair (r 0) (1+r 0))
      fun (i,j) => draw (x i.succ) (r i.succ) j) := by
  funext i
  rcases i with i|i|⟨i,j⟩ <;> simp [draw]

theorem rounds_eq (n : Nat) (a b : Nat → E) (x r : Fin n → E) (s : E) :
    run (rounds n) (state n a b x r s) =
      Sum.elim (pair (foldLow n r a 0) (foldLow n r b 0))
        (Sum.elim r (scalar (zerocheckRounds x s (zerocheckMessages n x r a b) r))) := by
  induction n generalizing a b s with
  | zero =>
    rw [rounds]
    simp only [state,run,Program.run_ret,Program.inputs_pair,Program.inputs_left,
      Program.inputs_right,Program.inputs_id,Sum.elim_inl,Sum.elim_inr]
    funext i
    rcases i with (i|i)|(i|i)
    · exact congrArg a (show i.val = 0 by omega)
    · exact congrArg b (show i.val = 0 by omega)
    · exact i.elim0
    · rfl
  | succ n ih =>
    let xt := fun i : Fin n => x i.succ
    let rt := fun i : Fin n => r i.succ
    let q := zerocheckMessageAt n xt a b
    let next := zerocheckRound (x 0) s q (r 0)
    have strip := splitDraws x r
    have join : (Sum.elim (scalar (r 0)) rt) ∘ (Wiring.ofFn (I := Scalar.sum (axis n))
        (O := axis (n+1)) (fun i => Fin.cases (.inl 0) Sum.inr i)).get = r := by
      funext i
      refine Fin.cases ?_ (fun j => ?_) i <;> simp [rt,scalar]
    rw [rounds]
    simp only [state,Linear.split,wires,run,Program.run_let,Program.run_annotate,Program.run_ret,Program.feed]
    simp -index only [← run.eq_def,Wiring.get_append,Wiring.get_left_eq,Wiring.get_right_eq,
      Wiring.get_id_eq,Function.comp_id,Linear.assoc,Sum.comp_elim,Sum.elim_comp_inl,
      Sum.elim_comp_inr,split_eq,strip,adjacent_eq]
    have hq := quadratic_eq n xt a b
    have hu := step_eq q (x 0) (r 0) s
    have hf := fold_eq n (r 0) a b
    have hr := ih (halveLow (r 0) a) (halveLow (r 0) b) xt rt next
    dsimp only at hq
    dsimp only [coordinate,draw] at hu
    dsimp only [state] at hr
    rw [hq,hu]
    simp only [pair,Sum.elim_comp_inl,Sum.elim_comp_inr,hf]
    rw [hr]
    simp only [Sum.elim_comp_inl,Sum.elim_comp_inr,join]
    unfold zerocheckRounds
    rw [moveRounds_succ]
    rfl

end Constructions.FlockTyped.Zerocheck
