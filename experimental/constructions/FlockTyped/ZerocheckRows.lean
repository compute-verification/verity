module

public import constructions.FlockTyped.ZerocheckRounds

/-! The two skip messages on arbitrary field tables. Computing each node
before receiving the outer point gives exactly the weighted sums used
by zerocheckTables. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Zerocheck
open Verity.Circuit Arithmetic Linear
open Shape (axis prod)

variable {E : Type} [Zero E] [Add E] [Mul E] (n : Nat)

def matrix (a : Nat → E) : (Matrix n).Pos → E :=
  fun (j,s) => a (s.val + 64*j.val)

def extend (w : Fin 64 → E) (a : Nat → E) (j : Nat) : E :=
  dot w fun s => a (s + 64*j)

theorem extend_eq (w : Fin 64 → E) (a : Nat → E) :
    run (collapse (2^n) 64) (Sum.elim w (matrix n a)) = fun i => extend w a i.val := by
  funext i
  unfold collapse
  erw [Arithmetic.run.eq_def,Program.run_seq,Program.run_ret]
  unfold Program.feed
  erw [Function.comp_apply,Wiring.get_ofFn,Program.run_mapWith]
  exact congrFun (readRow w (fun s => a (s + 64*i.val))) 0

def matrices (a b c : Nat → E) : (Trace n).Pos → E :=
  Sum.elim (matrix n a) (Sum.elim (matrix n b) (matrix n c))


theorem sample_eq (w : Fin 64 → E) (a b c : Nat → E) :
    run (sample n) (Sum.elim (matrices n a b c) w) =
      tables (2^n) (fun j => extend w a j * extend w b j) (extend w c) := by
  unfold sample run matrices
  refine Program.run_call (X := Row.sum (Matrix n)) (extend_eq n w a) ?_
  refine Program.run_call (X := Row.sum (Matrix n)) (extend_eq n w b) ?_
  refine Program.run_call (X := Row.sum (Matrix n)) (extend_eq n w c) ?_
  simp only [Program.run_let,Program.run_ret,Program.inputs_pair,Program.inputs_left,
    Program.inputs_right,Program.inputs_id,Sum.elim_inl,Sum.elim_inr]
  erw [← Arithmetic.run.eq_def, pointwise_eq (k := 2^n) mul]
  simp [tables,runMul,pair,scalar]

variable [OfNat E 1]

theorem rows_eq (x : Fin n → E) (u v : Fin 64 → Nat → E) :
    run (rows n) (Sum.elim (scalar 1) (Sum.elim x (fun (i,j) => tables (2^n) (u i) (v i) j))) =
      Sum.elim (fun i => sum (2^n) (fun j => eqAt x j * u i j))
        (fun i => sum (2^n) (fun j => eqAt x j * v i j)) := by
  unfold rows run
  refine Program.run_call (equality_eq n x) ?_
  erw [Program.run_let,Program.run_let,Program.run_ret]
  erw [Program.inputs_pair]
  simp only [Program.inputs_left,Program.inputs_right,Program.inputs_id,Sum.elim_inl,Sum.elim_inr]
  unfold unpair
  erw [Program.run_ret]
  funext j
  cases j with
  | inl i | inr i =>
    simp only [Program.feed,Function.comp_apply,Wiring.get_ofFn,Sum.elim_inl,Sum.elim_inr]
    erw [Program.run_mapWith]
    first
    | exact congrFun (weighted_eq n (eqAt x) (u i) (v i)) (.inl 0)
    | exact congrFun (weighted_eq n (eqAt x) (u i) (v i)) (.inr 0)

end Constructions.FlockTyped.Zerocheck
