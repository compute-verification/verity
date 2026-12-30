module

public import security.Proofs.Examples.Transfer.SampledNand
public import security.Proofs.Examples.Transfer.PairedMarks

/-! Matching dependence on the number of samples and spare gates.
    Report one on d products. Use those d gates and the s extra gates
    to distinguish 2*(d+s) positions of the private input. -/

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false
set_option autoImplicit false
namespace Verity.Transfer.OneCold
open Verity Program Classical FullHash SPOT
variable {m k d s : Nat} {rs : List (R m)}

def skip (d : Nat) (w : W m) (i : Fin m) :=
  if i.val < d then true else negated w.2 i

theorem skip_circuit (room : 2*(d+s) ≤ m) :
    X ⟶[BitOp.eval,fun _ => True,m+s] Complexity.joint (skip d) (paired room) := by
  let slot (i : Fin (m-d)) : Fin m := ⟨d+i.val,by omega⟩
  let a (i) : Port m := .inr (slot i,false)
  let b (i) : Port m := .inr (slot i,true)
  let out (j : Fin m) : Fin (m-d) ⊕ Port m :=
    if _ : j.val < d then .inr (.inl (.inr true))
    else .inl ⟨j.val-d,by omega⟩
  have first := parallel X a b
  have len : width (Fin (m-d)) = m-d := List.length_finRange
  rw [len] at first
  have h := add_pairs first Sum.inr (fun _ _ => rfl) out room
  have eq : (fun w => appendNand X a b w ∘ out) = skip d := by
    funext w i
    by_cases lo : i.val < d
    · simp [out,lo,appendNand,X,FixedGates.inputs,FixedGates.data,skip]
    have iden : slot ⟨i.val-d,by omega⟩ = i := Fin.ext (by simp [slot]; omega)
    simp [out,lo,appendNand,X,a,b,iden,FixedGates.inputs,skip,negated]
  rwa [eq,show m-d+(d+s) = m+s by omega] at h

private theorem union_bound (n b : Nat) (le : b ≤ n) (k : Nat) :
    n*n^k ≤ n*b^k + k*(n-b)*n^k := by
  induction k with
  | zero => simp
  | succ k ih =>
    have h := Nat.mul_le_mul_right n ih
    have h' := Nat.mul_le_mul_left n (Nat.mul_le_mul_left (n-b) (Nat.pow_le_pow_left le k))
    have eq : n*b^k*n = n*b^(k+1) + n*((n-b)*b^k) := by
      rw [Nat.pow_succ,← Nat.mul_add, Nat.mul_comm (n-b),← Nat.mul_add,Nat.add_sub_of_le le,
        Nat.mul_assoc]
    rw [Nat.add_mul,eq,Nat.mul_assoc (k*(n-b)),← Nat.pow_succ, Nat.mul_assoc,← Nat.pow_succ] at h
    rw [Nat.succ_mul,Nat.add_mul,Nat.pow_succ n]
    rw [Nat.mul_left_comm n (n-b) (n^k),Nat.mul_comm n (n^k)] at h'
    rw [Nat.pow_succ n] at h
    omega

private def bad (d : Nat) (r : R m) (i : Fin m) :=
  i.val < d ∧ r (i,false) = true ∧ r (i,true) = true

private theorem expected (coins : Uniform rs) (le : d ≤ m) :
    4 * (rs.map fun r => hits (List.finRange m) (bad d r)).sum = d*rs.length := by
  let fail (p : R m × Fin m) := bad d p.1 p.2
  have eq : hits (pairs rs (List.finRange m)) fail =
      (rs.map fun r => hits (List.finRange m) (bad d r)).sum := count_rows _ _ _
  rw [← eq,swap,count_rows,← first_count le]
  generalize List.finRange m = l
  induction l with
  | nil => simp [hits]
  | cons i l ih =>
    rw [List.map_cons,List.sum_cons,Nat.mul_add,ih]
    by_cases h : i.val < d
    · have a : hits rs (fun y => fail (i,y).swap) =
          hits rs (fun r => r (i,false) = true ∧ r (i,true) = true) := by
        apply List.countP_congr
        intro r _
        rw [Bool.eq_iff_iff]
        simp [fail,bad,h]
      rw [a,four coins]
      simp [hits,h,Nat.add_mul,Nat.add_comm]
    simp [h,fail,bad,hits]

private theorem check_many (coins : Uniform rs) (pos : 0 < m) (le : d ≤ m)
    (few : k*d ≤ 2*m) (x : Fin m) :
    (sample rs k).length ≤ 2 * hits (sample rs k) (checks (skip d) x) := by
  let ids := List.finRange m
  let yes r := hits (draws ids k) (fun js => checks (skip d) x (r,js))
  let errors r := hits ids (bad d r)
  have each (r : R m) : m*m^k ≤ m*yes r + k*errors r*m^k := by
    let good i := decide (¬(@decide (bad d r i) (propDecidable _)) = true)
    have eq : yes r = (ids.countP good)^k := by
      unfold yes
      rw [hits.count _ (fun js => js.all good) ?_,draws_count]
      intro js
      rw [checks,List.all_eq_true]
      apply forall_congr'
      intro i
      apply forall_congr'
      intro _
      by_cases lo : i.val < d <;> cases a : r (i,false) <;> cases b : r (i,true) <;>
        simp [good,skip,lo,bad,negated,nand,a,b]
    have total : m = errors r + ids.countP good :=
      (List.length_finRange (n := m)).symm.trans (List.length_eq_countP_add_countP _)
    rw [eq,show errors r = m - ids.countP good by omega]
    exact union_bound _ _ (by omega) _
  have sum (l : List (R m)) :
      m*(l.length*m^k) ≤ m*(l.map yes).sum + k*(l.map errors).sum*m^k := by
    induction l with
    | nil => simp
    | cons r l ih =>
      have p := each r
      simp only [List.length_cons,List.map_cons,List.sum_cons,Nat.succ_mul,Nat.mul_add,Nat.add_mul]
      omega
  have b := Nat.mul_le_mul_left 4 (sum rs)
  have bound : 4*(k*(rs.map errors).sum*m^k) ≤ 2*m*(rs.length*m^k) := by
    have c : 4*(rs.map errors).sum = d*rs.length := expected coins le
    rw [← Nat.mul_assoc,Nat.mul_left_comm 4 k,c,← Nat.mul_assoc k,Nat.mul_assoc (k*d)]
    exact Nat.mul_le_mul_right _ few
  rw [Nat.mul_add] at b
  rw [pairs_length,draws_length,List.length_finRange,count_rows]
  apply Nat.le_of_mul_le_mul_left (c := m) _ pos
  change m*(rs.length*m^k) ≤ m*(2*(rs.map yes).sum)
  rw [Nat.mul_left_comm m 2]
  rw [Nat.mul_assoc 2] at bound
  omega

theorem skip_success (coins : Uniform rs) (pos : 0 < m)
    (room : 2*(d+s) ≤ m) (few : k*d ≤ 2*m) :
    (d+s) * (pairs (List.finRange m) (sample rs k)).length ≤
      m * hits (pairs (List.finRange m) (sample rs k))
        (fun p => checks (skip d) p.1 p.2 ∧ Q p.1 (paired room (p.1,p.2.1))) := by
  have eq (x : Fin m) (z : R m × List (Fin m)) :
      (checks (skip d) x z ∧ Q x (paired room (x,z.1))) ↔
        x.val < 2*(d+s) ∧ checks (skip d) ⟨0,pos⟩ z := by
    rw [paired_correct room (x,z.1),and_comm]
    rfl
  simp only [eq]
  rw [pairs_length,List.length_finRange,Nat.mul_left_comm,count_rows]
  apply Nat.mul_le_mul_left
  let pass := checks (skip d) ⟨0,pos⟩
  have count (l : List (Fin m)) : (l.map (fun x =>
      hits (sample rs k) (fun z => x.val < 2*(d+s) ∧ pass z))).sum =
      hits l (fun x => x.val < 2*(d+s)) * hits (sample rs k) pass := by
    induction l with
    | nil => simp [hits]
    | cons x l ih =>
      rw [List.map_cons,List.sum_cons,ih]
      by_cases h : x.val < 2*(d+s) <;> simp [h,hits,Nat.add_mul,Nat.add_comm]
  rw [count,first_count room,Nat.mul_comm 2,Nat.mul_assoc]
  exact Nat.mul_le_mul_left _ (check_many coins pos (by omega) few _)

end Verity.Transfer.OneCold
