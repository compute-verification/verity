module

public import constructions.FlockTyped.Statement
public import Mathlib.Tactic
public import verity.circuits.Evaluation

/-! What one row of a circuit statement's constraints says: a gate's row holds where the gate follows its wires
(`gateRow_holds`), and `run`'s values follow every wire (`run_correct`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security

theorem foldl_xor (acc : Bool) (l : List Bool) : l.foldl (· ^^ ·) acc = (acc ^^ parity l) := by
  unfold parity
  induction l generalizing acc with
  | nil => simp
  | cons b l ih => rw [List.foldl_cons, List.foldl_cons, ih, ih (false ^^ b)]; simp

theorem parity_cons (b : Bool) (l : List Bool) : parity (b :: l) = (b ^^ parity l) := by
  rw [parity, List.foldl_cons, foldl_xor]; simp

/-- A row of M times x is the parity of x at the row's columns. -/
theorem apply_row {k : ℕ} (rows : Fin (2 ^ k) → List (Fin (2 ^ k))) (x : Fin (2 ^ k) → Bool) (i : Fin (2 ^ k)) :
    apply (fun i j => rowBit (rows i) j) x i = parity ((rows i).map x) := by
  have fold (l : List (Fin (2 ^ k))) (f : Fin (2 ^ k) → Bool) (acc : Bool) :
      l.foldl (fun acc j => acc ^^ f j) acc = (acc ^^ parity (l.map f)) := by
    rw [← foldl_xor, List.foldl_map]
  rw [apply, fold, Bool.false_xor]
  generalize rows i = row
  induction row with
  | nil =>
    have zero (l : List (Fin (2 ^ k))) : parity (l.map fun j => rowBit [] j && x j) = false := by
      induction l with
      | nil => rfl
      | cons a l ih => rw [List.map_cons, parity_cons, ih]; simp [rowBit]
    exact zero _
  | cons a row ih =>
    have add (l : List (Fin (2 ^ k))) (f g : Fin (2 ^ k) → Bool) :
        parity (l.map fun j => f j ^^ g j) = (parity (l.map f) ^^ parity (l.map g)) := by
      induction l with
      | nil => rfl
      | cons a l ih => simp only [List.map_cons, parity_cons, ih]; cases f a <;> cases g a <;> simp
    have one (l : List (Fin (2 ^ k))) (once : l.Nodup) :
        parity (l.map fun j => decide (a = j) && x j) = (decide (a ∈ l) && x a) := by
      induction l with
      | nil => rfl
      | cons b l ih =>
        rw [List.map_cons, parity_cons, ih once.of_cons]
        by_cases h : a = b
        · subst h; simp [(List.nodup_cons.mp once).1]
        · simp [h]
    have split (j : Fin (2 ^ k)) : (rowBit (a :: row) j && x j) = ((decide (a = j) && x j) ^^ (rowBit row j && x j)) := by
      unfold rowBit
      rw [List.count_cons]
      by_cases h : a = j
      · subst h
        rcases Nat.mod_two_eq_zero_or_one (row.count a) with e | e <;> cases x a <;> simp [Nat.add_mod, e]
      · simp [h]
    simp only [split]
    rw [add, one _ (List.nodup_finRange _), ih, List.map_cons, parity_cons]
    simp

/-- That the row at column c holds on the bits x. -/
def RowHolds (x : ℕ → Bool) (r : Row) (c : ℕ) : Prop := (parity (r.1.map x) && parity (r.2.map x)) = x c

/-- The row of a copy, a free column's at its own. -/
theorem rowHolds_copy (x : ℕ → Bool) (one : x 0 = true) (c c' : ℕ) : RowHolds x ([c'], [0]) c ↔ x c' = x c := by
  simp [RowHolds, parity, one]

theorem op_row {n : ℕ} (op : RowOp n) (x : ℕ → Bool) (one : x 0 = true) (column : Fin n → ℕ) :
    (parity ((op.row column).1.map x) && parity ((op.row column).2.map x)) = op.eval fun j => x (column j) := by
  cases op with
  | one => simp [RowOp.row, RowOp.eval, parity, one]
  | product a b => simp [RowOp.row, RowOp.eval, List.map_ofFn, Function.comp_def]

/-- **A gate's row holds** where the gate follows its wires, every gate read at its column. -/
theorem gateRow_holds (d : CircuitDescription RowOp) (x : ℕ → Bool) (one : x 0 = true) (column : ℕ → ℕ) (g : d.Gate) :
    RowHolds x (gateRow (d.gate g) (column g) fun j => column j) (column g) ↔
      d.correctAt RowOp.eval (fun g => x (column g)) g := by
  unfold CircuitDescription.correctAt
  cases d.gate g with
  | input => simp [gateRow, rowHolds_copy x one]
  | apply op source => rw [gateRow, RowHolds, op_row _ _ one]; exact eq_comm

theorem run_get (d : CircuitDescription RowOp) (x : ℕ → Bool) (g : d.Gate) :
    (run d x).getD g false = d.evaluate RowOp.eval (fun g => x g) g := by
  suffices all : ∀ n (h : n ≤ d.size), let t := Nat.fold n (fun i hi t => t.push (gateValue d x t ⟨i, hi.trans_le h⟩)) #[]
      t.size = n ∧ ∀ g (hg : g < n), t.getD g false = d.evaluate RowOp.eval (fun g => x g) ⟨g, hg.trans_le h⟩ from
    (all d.size le_rfl).2 g g.isLt
  intro n
  induction n with
  | zero => intro _; simp
  | succ n ih =>
    intro h
    obtain ⟨size, get⟩ := ih (by omega)
    simp only [Nat.fold_succ]
    refine ⟨by rw [Array.size_push, size], fun g hg => ?_⟩
    rw [Array.getD_eq_getD_getElem?, Array.getElem?_push, size]
    split
    · next e =>
      subst e
      rw [CircuitDescription.evaluate, Option.getD_some, gateValue]
      cases gate : d.gate ⟨g, h⟩ with
      | input => rfl
      | apply op source =>
        exact congrArg op.eval (funext fun j => get _ (source j).isLt)
    · rw [← Array.getD_eq_getD_getElem?]; exact get g (by omega)

/-- **`run` follows every wire**, and keeps its inputs. -/
theorem run_correct (d : CircuitDescription RowOp) (x : ℕ → Bool) (g : d.Gate) :
    d.correctAt RowOp.eval (fun g => (run d x).getD g false) g := by
  rw [funext (run_get d x)]; exact d.evaluate_correct _ _ g

theorem run_input (d : CircuitDescription RowOp) (x : ℕ → Bool) (g : d.Gate) (input : d.computed g = false) :
    (run d x).getD g false = x g := by
  rw [run_get]; exact d.evaluate_input _ _ g input

end Constructions.FlockTyped
