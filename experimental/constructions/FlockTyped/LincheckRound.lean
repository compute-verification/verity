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

private theorem reshape_get {I O : Shape} {h : I.width = O.width} {j : O.Pos} {i : I.Pos}
    (eq : (O.order.index j).val = (I.order.index i).val) :
    (Wiring.reshape I O h).get j = i := by
  have e := congrArg I.order.name (Fin.ext ((Wiring.index_reshape I O h j).trans eq))
  simpa only [I.order.name_index] using e

theorem byColumn_eq :
    run (byColumn h) (tables (h+h) c z) = fun (i,j) => values h c z i.val j := by
  funext ⟨i,j⟩
  simp only [byColumn, run, Program.run_seq, Program.run_ret, Program.feed,
    Function.comp_apply]
  erw [Wiring.get_transpose]
  suffices ∀ e, (Wiring.reshape (Tables (h+h)) (prod Column (axis h)) e).get (j,i) =
      column h i j by
    erw [this]
    rcases j with (a|a) | (a|a) <;> rfl
  intro e
  apply reshape_get
  rcases j with (a|a) | (a|a) <;> have ha : a = (0 : Fin 1) := Subsingleton.elim _ _ <;> subst a
  · change h * 0 + i.val = i.val
    simp
  · change h * 1 + i.val = i.val + h
    simp [Nat.add_comm]
  · change h * 2 + i.val = h+h+i.val
    omega
  · change h * 3 + i.val = h+h+(i.val+h)
    omega

theorem unpair_eq (x : (prod (axis h) Pair).Pos → E) :
    run (unpair h) x = Sum.elim (fun i => x (i,.inl 0)) (fun i => x (i,.inr 0)) := by
  funext j
  simp only [unpair,run,Program.run_seq,Program.run_ret,Program.feed,Function.comp_apply]
  have e : ∀ k, (Wiring.reshape (prod Pair (axis h)) (Tables h) k).get j =
      Sum.elim (fun i => (Sum.inl (0 : Fin 1),i)) (fun i => (Sum.inr (0 : Fin 1),i)) j := by
    intro k
    apply reshape_get
    cases j with
    | inl i => change i.val = h * 0 + i.val; simp
    | inr i => change h + i.val = h * 1 + i.val; simp
  erw [e]
  cases j <;> simp only [Sum.elim_inl,Sum.elim_inr] <;> erw [Wiring.get_transpose]

theorem zeros {I : Shape} (x : I.Pos → E) : run (zero I) x = scalar 0 := by
  funext j
  exact runZero x j

theorem message_eq :
    run (message h) (tables (h+h) c z) =
      pair (lincheckMessage h c z).1 (lincheckMessage h c z).2 := by
  simp only [message, wires, run, Program.run_let, Program.run_ret, Program.feed]
  simp -index only [← run.eq_def, Wiring.get_append, Wiring.get_left_eq, Wiring.get_right_eq, Wiring.get_id_eq, Function.comp_id, assoc,
    Sum.comp_elim, Sum.elim_comp_inl, Sum.elim_comp_inr, columns, zeros]
  funext j
  change run (.scan h accumulate) (Program.reverseInputs (S := Pair) (X := Column)
    h (pair 0 0) (values h c z)) (.inl j) = _
  erw [Arithmetic.run.eq_def, Program.run_scan_foldr accumulate (values h c z) h (pair 0 0) j
    (fun i a => summand h c z i j + a) (accumulate_eq h c z j)]
  cases j <;> rfl

theorem foldBoth_eq (r : E) :
    run (foldBoth h) (Sum.elim (tables (h+h) c z) (scalar r)) =
      tables h (halveHigh h r c) (halveHigh h r z) := by
  simp only [foldBoth, run, Program.run_let, Program.run_ret, Program.feed]
  simp -index only [← run.eq_def, Wiring.get_append, Wiring.get_left_eq, Wiring.get_right_eq, Wiring.get_id_eq, Function.comp_id, assoc,
    Sum.comp_elim, Sum.elim_comp_inl, Sum.elim_comp_inr]
  rw [byColumn_eq,unpair_eq]
  funext i
  cases i with
  | inl i | inr i =>
    simp -index only [Function.comp_apply, Sum.elim_inl, Sum.elim_inr, scan]
    erw [Arithmetic.run.eq_def]
    erw [Program.run_scan_fixed foldColumn keep]
    exact foldColumn_eq r h c z i.val _

theorem round_eq (claim r : E) :
    run (round h) (Sum.elim (tables (h+h) c z) (pair claim r)) =
      Sum.elim (tables h (halveHigh h r c) (halveHigh h r z))
        (scalar (update claim (lincheckMessage h c z) r)) := by
  let q := lincheckMessage h c z
  unfold round run
  refine Program.run_call (message_eq h c z) ?_
  refine Program.run_call (advance_eq claim q.1 q.2 r) ?_
  refine Program.run_call (foldBoth_eq h c z r) ?_
  rw [Program.run_ret]
  simp only [Program.inputs_pair, Program.inputs_right, Program.inputs_left,
    Program.inputs_id, Sum.elim_inl, Sum.elim_inr]
  rfl

open scoped Program

def innerProduct (k : Nat) : Circuit (Tables k) Scalar :=
  let is := List.finRange k
  let rows : Circuit (Tables k) (prod (axis is.length) Pair) :=
    .ret (.ofFn fun (i,j) => Sum.map (fun _ => is.get i) (fun _ => is.get i) j)
  program xy do
    let s ← zero _ xy
    let pairs ← rows xy
    let (total,unused) ← scan is.length Arithmetic.mulAdd (s,pairs)
    return total

theorem innerProduct_eq (k : Nat) (x y : Fin k → E) :
    run (innerProduct k) (Sum.elim x y) =
      scalar ((List.finRange k).foldl (fun a i => a + x i * y i) 0) := by
  let is := List.finRange k
  have h := Program.run_scan_foldl (eval := @eval E _ _ _) (test := fun _ => false)
    Arithmetic.mulAdd scalar (fun i => pair (x i) (y i)) (fun a i => a + x i * y i)
    (fun a i => mulAdd_eq a (x i,y i)) is 0
  have rows : Sum.elim x y ∘ (Wiring.ofFn (I := Tables k) (O := prod (axis is.length) Pair)
      (fun (i,j) => Sum.map (fun _ => is.get i) (fun _ => is.get i) j)).get =
      fun (i,j) => pair (x (is.get i)) (y (is.get i)) j := by
    funext ⟨i,j⟩
    rw [Function.comp_apply, Wiring.get_ofFn]
    cases j <;> rfl
  simp only [innerProduct, run, Program.run_let, Program.run_ret, Program.feed]
  simp -index only [← run.eq_def,Wiring.get_append,Wiring.get_left_eq,Wiring.get_right_eq,
    Wiring.get_id_eq,Function.comp_id,Linear.assoc,Sum.comp_elim,Sum.elim_comp_inl,
    Sum.elim_comp_inr,zeros]
  simp only [is] at rows
  rw [rows]
  exact h

/-- Evaluate a list of pairs in order, including repeated or empty inputs. -/
def sumProducts {α : Type} (xs : List α) (x y : α → E) : E :=
  collect (M := Id) (innerProduct xs.length) (Sum.elim (x ∘ xs.get) (y ∘ xs.get)) (· 0)

theorem sumProducts_eq {α : Type} (xs : List α) (x y : α → E) :
    sumProducts xs x y = xs.foldl (fun a z => a + x z * y z) 0 := by
  unfold sumProducts
  erw [collect_eq,innerProduct_eq]
  have e : (List.finRange xs.length).map xs.get = xs := by apply List.ext_getElem <;> simp
  simpa only [List.foldl_map,Function.comp_def,scalar] using
    congrArg (List.foldl (fun a z => a + x z * y z) 0) e

end Constructions.FlockTyped.Linear
