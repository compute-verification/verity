module

public import constructions.Common.MerkleQueries

/-! The program's address is a list of input bits, low bit first. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.Common.Merkle
open Verity.Circuit
open Shape (axis prod)

variable {Op : Nat → Type} [GateCodec Op] {D R : Shape} {V : Type}
  (eval : ∀ {n}, Op n → (Fin n → V) → V) (test : V → Bool)
  (flag : Bool → V) (ok : ∀ b, test (flag b) = b)

def address (n i : Nat) (j : Fin n) := flag (decide ((i >>> j.val) % 2 ≠ 0))

def layer (n : Nat) (f : Nat → D.Pos → V) : (Layer D n).Pos → V :=
  fun (i,j) => f i.val j

theorem split_eq (n i : Nat) :
    (splitAddress (Op := Op) n).run eval test (address flag (n+1) i) =
      Sum.elim (fun _ => flag (decide (i%2 ≠ 0))) (address flag n (i/2)) := by
  funext j
  cases j <;> simp [splitAddress,Program.run_ret,Program.feed,address,Nat.shiftRight_succ_inside]

include ok in
theorem halve_eq (m : Nat) (f : Nat → R.Pos → V) (b sibling : Bool) :
    (halve (Op := Op) R m sibling).run eval test
        (Sum.elim (layer (m*2) f) (fun _ => flag b)) =
      layer m (fun i => f (2*i + (b ^^ sibling).toNat)) := by
  unfold halve
  erw [Program.run_branch]
  simp only [Sum.elim_inr,ok]
  cases b <;> cases sibling <;> funext ⟨i,j⟩ <;>
    simp [Program.run_seq,Program.run_ret,parity,layer] <;>
    erw [Program.run_bundles] <;> simp [Program.feed,layer]

include ok in
theorem lookup_eq (n i : Nat) (hi : i < 2^n) (f : Nat → R.Pos → V) :
    (lookup (Op := Op) R n).run eval test
      (Sum.elim (layer (count 1 n) f) (address flag n i)) = f i := by
  induction n generalizing i f with
  | zero =>
    have : i = 0 := by simpa using hi
    subst i
    funext j
    simp [lookup,Program.run_ret,Program.feed,layer]
  | succ n ih =>
    have lt : i/2 < 2^n := by rw [Nat.pow_succ] at hi; omega
    rw [lookup]
    simp only [Program.run_let,Program.run_ret,Program.inputs_pair,Program.inputs_left,
      Program.inputs_right,Program.inputs_id,Sum.elim_inl,Sum.elim_inr]
    erw [Program.inputs_left,Program.inputs_id]
    rw [split_eq eval test flag n i]
    simp only [Sum.elim_inr,Sum.elim_inl]
    erw [halve_eq eval test flag ok (count 1 n) f (decide (i%2 ≠ 0)) false]
    erw [ih (i/2) lt]
    congr 1
    simp
    by_cases h : i%2 = 1
    · simp only [h, decide_true, Bool.toNat_true, show 2*(i/2)+1 = i by omega]
    · simp only [decide_eq_false h, Bool.toNat_false, Nat.add_zero, show 2*(i/2) = i by omega]

theorem directions_length {A : Type} (i : Nat) (xs : List A) :
    (directions flag i xs).length = xs.length := by
  induction xs generalizing i <;> simp [directions, *]

theorem direction_at {A : Type} (i : Nat) (xs : List A) (j : Nat) (h : j < xs.length) :
    (directions flag i xs)[j]'(by rw [directions_length]; exact h) =
      (flag (decide ((i >>> j) % 2 ≠ 0)), xs[j]) := by
  induction xs generalizing i j with
  | nil => simp at h
  | cons x xs ih =>
    cases j with
    | zero => simp [directions]
    | succ j =>
      have lt : j < xs.length := by simpa using h
      simpa [directions,Nat.shiftRight_succ_inside] using ih (i/2) j lt

variable (hash : Program Op (D.sum D) D)

include ok in
theorem climb_layer (k i : Nat) (a : D.Pos → V) (s : Fin k → D.Pos → V) :
    (climbProgram hash k).run eval test
      (Sum.elim a fun (j,t) => Sum.elim (fun _ => address flag k i j) (s j) t) =
    climb (combine hash eval test) a i (List.ofFn s) := by
  have h := climbProgram_eq hash eval test flag ok a i (List.ofFn s)
  dsimp only at h
  let es := directions flag i (List.ofFn s)
  have len : es.length = k := by simp [es,directions_length]
  have lift (n : Nat) (e : es.length = n) :
      (climbProgram hash n).run eval test (Sum.elim a fun (j,t) =>
        edge (es.get (Fin.cast e.symm j)) t) =
        climb (combine hash eval test) a i (List.ofFn s) := by
    subst n
    exact h
  refine Eq.trans ?_ (lift k len)
  congr 1
  funext j
  cases j with
  | inl => rfl
  | inr q =>
    obtain ⟨j,t⟩ := q
    simp only [Sum.elim_inr,es,List.get_eq_getElem,Fin.val_cast]
    erw [direction_at flag i (List.ofFn s) j.val (by simp)]
    simp [edge,address]

theorem edges_eq (c k i : Nat) (s : Fin k → D.Pos → V) :
    (edges (Op := Op) D c k).run eval test
      (Sum.elim (address flag (c+k) i) (fun (j,t) => s j t)) =
    Sum.elim (address flag c (i >>> k))
      (fun (j,t) => Sum.elim (fun _ => address flag k i j) (s j) t) := by
  funext q
  cases q with
  | inl j =>
    simp [edges,Program.run_ret,Program.feed,address,Nat.shiftRight_add,Nat.add_comm]
  | inr q =>
    obtain ⟨j,t⟩ := q
    cases t <;> simp [edges,Program.run_ret,Program.feed,address]

include ok in
/-- Check a row and its siblings against the cap entry named by the
remaining high bits. The result holds for an arbitrary supplied path. -/
theorem checkProgram_eq (leaf : Program Op R D) (equal : Program Op (D.sum D) (axis 1))
    (c k i : Nat) (hi : i >>> k < 2^c)
    (cap : Nat → D.Pos → V) (row : R.Pos → V) (s : Fin k → D.Pos → V) :
    (checkProgram leaf hash equal c k).run eval test
      (Sum.elim (layer (count 1 c) cap) (Sum.elim (address flag (c+k) i)
        (Sum.elim row (fun (j,t) => s j t)))) =
    equal.run eval test (Sum.elim
      (climb (combine hash eval test) (leaf.run eval test row) i (List.ofFn s)) (cap (i >>> k))) := by
  unfold checkProgram
  erw [Program.run_let,Program.run_let,Program.run_let,Program.run_let,Program.run_let,Program.run_ret]
  simp only [Program.inputs_pair,Program.inputs_left,
    Program.inputs_right,Program.inputs_id,Sum.elim_inl,Sum.elim_inr]
  rw [edges_eq eval test flag c k i s]
  simp only [Sum.elim_inl]
  erw [Program.inputs_pair]
  simp only [Program.inputs_left,Program.inputs_right,Program.inputs_id,Sum.elim_inl,Sum.elim_inr]
  erw [lookup_eq eval test flag ok c _ hi cap,climb_layer eval test flag ok hash k i (leaf.run eval test row) s]

end Constructions.Common.Merkle
