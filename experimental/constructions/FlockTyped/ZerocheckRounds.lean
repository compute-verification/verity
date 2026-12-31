module

public import constructions.FlockTyped.ZerocheckSession

/-! Both sumchecks fold the same pair of tables. Zerocheck pairs adjacent
entries and weights each resulting quadratic by the remaining point. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Zerocheck
open Verity.Circuit Arithmetic Linear
open Shape (axis prod)
variable {E : Type} [Zero E] [Add E] [Mul E]

theorem terms_eq (h : Nat) (c z : Nat → E) (i : Nat) :
    run terms (values h c z i) = summand h c z i := by
  funext j
  cases j <;> simp only [terms, values, summand, pair, run, Program.run_let, Program.run_ret,
    Program.feed] <;> simp -index [← run.eq_def, runMul, runAdd, scalar]


theorem equality_eq [OfNat E 1] (n : Nat) (x : Fin n → E) :
    run (equality n) (Sum.elim (scalar 1) x) = fun i => eqAt x i.val := by
  induction n with
  | zero =>
    funext i
    simp [equality,run,Program.run_ret,Program.feed,scalar,eqAt]
  | succ n ih =>
    rw [equality]
    have parts : x ∘ (Wiring.ofFn (I := axis (n+1)) (O := (axis n).sum Scalar)
        (Sum.elim Fin.castSucc (fun _ => Fin.last n))).get =
        Sum.elim (fun i => x i.castSucc) (scalar (x (Fin.last n))) := by
      funext i
      cases i <;> simp [scalar]
    simp only [run,Program.run_let,Program.run_ret,Program.feed]
    simp -index only [← run.eq_def,Wiring.get_append,Wiring.get_left_eq,Wiring.get_right_eq,
      Wiring.get_id_eq,Function.comp_id,Linear.assoc,Sum.comp_elim,Sum.elim_comp_inl,
      Sum.elim_comp_inr,parts,ih]
    funext i
    simp only [Function.comp_apply,Wiring.get_ofFn]
    erw [Arithmetic.run.eq_def,Program.run_map,← Arithmetic.run.eq_def,runMul]
    rw [eqAt_succ]
    simp only [Function.comp_apply,Wiring.get_ofFn,Sum.elim_inl,Sum.elim_inr]
    congr 1
    · exact eqAt_congr _ fun j hj => by simp [Nat.testBit_mod_two_pow,hj]
    · split <;> simp [runAdd,scalar]

def group (n : Nat) (a : Nat → E) (i : Nat) : E :=
  if i < 2^n then a (2*i) else a (2*(i-2^n)+1)

theorem adjacent_eq (n : Nat) (a b : Nat → E) :
    run (adjacent n) (tables (2^(n+1)) a b) = tables (2^n+2^n) (group n a) (group n b) := by
  funext i
  cases i <;> simp [adjacent,run,Program.run_ret,Program.feed,tables,group,apply_ite] <;> split <;> omega

theorem fold_eq (n : Nat) (r : E) (a b : Nat → E) :
    run (foldBoth (2^n)) (Sum.elim (tables (2^n+2^n) (group n a) (group n b)) (scalar r)) =
      tables (2^n) (halveLow r a) (halveLow r b) := by
  rw [foldBoth_eq]
  funext i
  cases i <;> simp [tables,halveHigh,halveLow,group,Nat.not_lt.mpr (Nat.le_add_left _ _)]

theorem products_eq (n : Nat) (a b : Nat → E) :
    let t := fun (i,j) => values (2^n) (group n a) (group n b) (Fin.val (n := 2^n) i) j
    run (unpair (2^n)) (run (terms.map (2^n)) t) =
      tables (2^n) (fun i => a (2*i+1) * b (2*i+1))
        (fun i => (a (2*i) + a (2*i+1)) * (b (2*i) + b (2*i+1))) := by
  intro t
  funext i
  cases i with
  | inl i | inr i =>
    simp only [unpair,run,Program.run_ret,Program.feed,Function.comp_apply,Wiring.get_ofFn,
      Sum.elim_inl,Sum.elim_inr]
    erw [Program.run_map]
    erw [← Arithmetic.run.eq_def, terms_eq (2^n) (group n a) (group n b) i.val]
    simp [summand,tables,pair,scalar,group,Nat.not_lt.mpr (Nat.le_add_left _ _)]

theorem weighted_eq (n : Nat) (e u v : Nat → E) :
    run (weighted n) (Sum.elim (fun i => e i.val) (tables (2^n) u v)) =
      pair (sum (2^n) fun i => e i * u i) (sum (2^n) fun i => e i * v i) := by
  unfold weighted run tables
  refine Program.run_call (product_eq (2^n) e u) ?_
  refine Program.run_call (product_eq (2^n) e v) ?_
  rw [Program.run_ret]
  simp only [Program.inputs_pair,Program.inputs_left,Program.inputs_right,Program.inputs_id,
    Sum.elim_inl,Sum.elim_inr]
  rfl

theorem quadratic_eq [OfNat E 1] (n : Nat) (x : Fin n → E) (a b : Nat → E) :
    let q := zerocheckMessageAt n x a b
    run (quadratic n) (Sum.elim (tables (2^n+2^n) (group n a) (group n b))
      (Sum.elim (scalar 1) x)) = pair q.1 q.2 := by
  intro q
  unfold quadratic run
  refine Program.run_call (equality_eq n x) ?_
  have hc := columns (2^n) (group n a) (group n b) id
  simp only [id_eq] at hc
  simp only [Program.run_let,Program.run_ret,Program.feed]
  simp -index only [← run.eq_def,Wiring.get_append,Wiring.get_left_eq,Wiring.get_right_eq,
    Wiring.get_id_eq,Function.comp_id,Linear.assoc,Sum.comp_elim,Sum.elim_comp_inl,Sum.elim_comp_inr,hc]
  have hp := products_eq n a b
  dsimp only at hp
  rw [hp,weighted_eq]
  simp [q,zerocheckMessage]

end Constructions.FlockTyped.Zerocheck
