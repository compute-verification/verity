module

public import security.Proofs.Examples.Transfer.Guess
public import security.Proofs.Examples.Transfer.Product

@[expose] public section

set_option autoImplicit false
namespace Verity.Transfer.FullHash
open Verity Classical
variable {k w : Nat}

/-- Columns are consecutive runs of w bits. -/
def addr (i : Fin k) (j : Fin w) : Fin (w*k) :=
  ⟨j.val + w*i.val,by
    have h := Nat.mul_le_mul_left w i.isLt
    rw [Nat.mul_succ] at h
    omega⟩

theorem addr_eq {i a : Fin k} {j b : Fin w} (eq : addr i j = addr a b) :
    i = a ∧ j = b := by
  have e := congrArg Fin.val eq
  change j.val + w*i.val = b.val + w*a.val at e
  have p := congrArg (· % w) e
  rw [Nat.add_mul_mod_self_left,Nat.add_mul_mod_self_left,
    Nat.mod_eq_of_lt j.isLt,Nat.mod_eq_of_lt b.isLt] at p
  have z := congrArg (· / w) e
  rw [Nat.add_mul_div_left _ _ (Nat.zero_lt_of_lt j.isLt),
    Nat.add_mul_div_left _ _ (Nat.zero_lt_of_lt j.isLt),
    Nat.div_eq_of_lt j.isLt,Nat.div_eq_of_lt b.isLt] at z
  exact ⟨Fin.ext (by omega),Fin.ext p⟩

def parity (w k : Nat) (x : Bits (w*k)) (i : Fin k) :=
  (((List.finRange w).countP (fun j => x (addr i j))) % 2 == 1)

theorem parity_flip (x : Bits (w*k)) (i a : Fin k) (j : Fin w) :
    parity w k (flip (addr i j) x) a =
      if a = i then !(parity w k x a) else parity w k x a := by
  unfold parity
  by_cases h : a = i
  · subst a
    let l := (List.finRange w).erase j
    have same : l.countP (fun b => flip (addr i j) x (addr i b)) =
        l.countP (fun b => x (addr i b)) := by
      refine List.countP_congr fun b hb => ?_
      have ne := ((List.nodup_finRange w).mem_erase_iff.mp hb).1
      simp [flip,show addr i b ≠ addr i j from fun e => ne (addr_eq e).2]
    have p := List.perm_cons_erase (List.mem_finRange j)
    rw [p.countP_eq (fun b => flip (addr i j) x (addr i b)),
      p.countP_eq (fun b => x (addr i b)),List.countP_cons,List.countP_cons,
      show List.countP _ ((List.finRange w).erase j) = _ from same]
    generalize List.countP (fun b => x (addr i b)) ((List.finRange w).erase j) = z
    cases e : x (addr i j) <;> apply Bool.eq_iff_iff.mpr <;> simp [flip,e] <;> omega
  · have eq : (fun b => flip (addr i j) x (addr a b)) = fun b => x (addr a b) := by
      funext b
      simp [flip,show addr a b ≠ addr i j from fun e => h (addr_eq e).1]
    rw [eq,ite_eq_right h]

end Verity.Transfer.FullHash
