module

public import constructions.FlockTyped.LincheckCircuitLaw

/-! Agreement with Flock's prover and verifier on two arbitrary tables. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Linear
open Verity.Circuit Arithmetic
open Shape (axis prod batch)
variable {E : Type}
def tables (n : Nat) (c z : Nat → E) : (Tables n).Pos → E :=
  Sum.elim (fun i => c i.val) (fun i => z i.val)

variable (h : Nat) (c z : Nat → E)

theorem columns (order : Fin h → Fin h) :
    tables (h+h) c z ∘ (Wiring.ofFn (O := prod (axis h) Column)
      (fun (i,j) => column h (order i) j)).get =
      fun (i,j) => values h c z (order i).val j := by
  funext ⟨i,j⟩
  rw [Function.comp_apply, Wiring.get_ofFn]
  rcases j with (a|a) | (a|a) <;> rfl

variable [Zero E] [Add E] [Mul E]
section
variable {I A B : Shape}
theorem getAppend (a : Wiring I A) (b : Wiring I B) :
    (a.append b).get = Sum.elim a.get b.get := by funext j; cases j <;> simp
theorem getLeft (a : Wiring I A) : (Wiring.left B a).get = Sum.inl ∘ a.get := by funext; simp
theorem getRight (a : Wiring I A) : (Wiring.right B a).get = Sum.inr ∘ a.get := by funext; simp
theorem getId (s : Shape) : (Wiring.id s).get = id := by funext; simp
theorem assoc {W X Y Z : Type} (f : Y → Z) (g : X → Y) (h : W → X) :
    f ∘ (g ∘ h) = (f ∘ g) ∘ h := rfl
end

theorem zeros {I : Shape} (x : I.Pos → E) : run (zero I) x = scalar 0 := by
  funext j
  exact runZero x j

theorem message_eq :
    run (message h) (tables (h+h) c z) =
      pair (lincheckMessage h c z).1 (lincheckMessage h c z).2 := by
  simp only [message, wires, run, Program.run_let, Program.run_ret, Program.feed]
  simp -index only [← run.eq_def, getAppend, getLeft, getRight, getId, Function.comp_id, assoc,
    Sum.comp_elim, Sum.elim_comp_inl, Sum.elim_comp_inr, columns, zeros]
  funext j
  change run (.scan h accumulate) (backwards (S := Pair) (X := Column)
    h (pair 0 0) (values h c z)) (.inl j) = _
  rw [reduce _ _ _ _ _ (fun i => summand h c z i j) (accumulate_eq h c z j)]
  cases j <;> rfl

theorem foldBoth_eq (r : E) :
    run (foldBoth h) (Sum.elim (tables (h+h) c z) (scalar r)) =
      tables h (halveHigh h r c) (halveHigh h r z) := by
  simp only [foldBoth, run, Program.run_let, Program.run_ret, Program.feed]
  simp -index only [← run.eq_def, getAppend, getLeft, getRight, getId, Function.comp_id, assoc,
    Sum.comp_elim, Sum.elim_comp_inl, Sum.elim_comp_inr]
  erw [columns h c z id]
  funext i
  cases i with
  | inl i | inr i =>
    simp -index only [Function.comp_apply, Wiring.get_ofFn, Sum.elim_inl, Sum.elim_inr, scan]
    erw [Arithmetic.run.eq_def]
    erw [Program.run_scan, Verity.Dataflow.Program.iterateM_fixed (run foldColumn) keep]
    exact foldColumn_eq r h c z i.val _

theorem round_eq (claim r : E) :
    run (round h) (Sum.elim (tables (h+h) c z) (pair claim r)) =
      Sum.elim (tables h (halveHigh h r c) (halveHigh h r z))
        (scalar (update claim (lincheckMessage h c z) r)) := by
  simp only [round, run, Program.run_let, Program.run_annotate, Program.run_ret, Program.feed]
  simp -index only [← run.eq_def, pair, getAppend, getLeft, getRight, getId, Function.comp_id, assoc,
    Sum.comp_elim, Sum.elim_comp_inl, Sum.elim_comp_inr, message_eq]
  erw [advance_eq claim (lincheckMessage h c z).1 (lincheckMessage h c z).2 r]
  simp only [pair, Sum.elim_comp_inl, Sum.elim_comp_inr]
  erw [foldBoth_eq h c z r]

end Constructions.FlockTyped.Linear
