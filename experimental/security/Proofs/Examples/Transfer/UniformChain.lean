module

public import security.Proofs.Examples.Transfer.NandChain
public import security.Proofs.Transfer.Density
public import security.Proofs.Transfer.Cover

/-! Independent fair inputs give a cheap way to predict the very
    same output vector. A zero resets the accumulator to true. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.NandChain
open Verity Program Classical
variable {d m k : Nat}

theorem propagate (z : Bits (d+1)) (start : Fin (d+1)) (fits : start.val+k ≤ d)
    (ne : state z (start.val+k) ≠ suffix start z k) : ∀ j : Fin k,
    z ⟨start.val+j.val+1,by omega⟩ = true := by
  induction k with
  | zero => exact fun i => Fin.elim0 i
  | succ k ih =>
    let u : Fin (d+1) := ⟨start.val+k+1,by omega⟩
    rw [← Nat.add_assoc,state,suffix] at ne
    have bit : z u = true := by
      cases h : z u with
      | false =>
        unfold u at h
        exact False.elim (ne (by simp [show start.val+k < d by omega,FullHash.nand,h]))
      | true => rfl
    have diff : state z (start.val+k) ≠ suffix start z k := by
      intro same
      exact ne (by simp [show start.val+k < d by omega,same])
    intro j
    by_cases last : j.val = k
    · have eq : (⟨start.val+j.val+1,by omega⟩ : Fin (d+1)) = u :=
        Fin.ext (by simp [u,last])
      rw [eq]
      exact bit
    exact ih (by omega) diff ⟨j.val,by omega⟩

/-- Failure on any cell requires k consecutive ones. -/
theorem uniform_error {rs : List (Leaf m d → Bool)} (coins : Uniform rs)
    (start : Fin (d+1)) (last : start.val+k = d) :
    2^k * hits rs (fun r => ∃ i : Fin m,
      state (fun j => r (i,j)) d ≠ suffix start (fun j => r (i,j)) k) ≤ m*rs.length := by
  let bad (i : Fin m) (r : Leaf m d → Bool) :=
    state (fun j => r (i,j)) d ≠ suffix start (fun j => r (i,j)) k
  have each (i : Fin m) : 2^k * hits rs (bad i) ≤ 1*rs.length := by
    let p : Fin k → Leaf m d := fun j => (i,⟨start.val+j.val+1,by omega⟩)
    have inj : Function.Injective p := by
      intro j l eq
      have e : start.val+j.val+1 = start.val+l.val+1 :=
        congrArg (fun x : Leaf m d => x.2.val) eq
      exact Fin.ext (by omega)
    have nd : ((List.finRange k).map p).Nodup :=
      List.pairwise_map.mpr ((List.nodup_finRange _).imp fun ne eq => ne (inj eq))
    have forced r (h : bad i r) (j : Fin k) : r (p j) = true := by
      apply propagate (fun a => r (i,a)) start (Nat.le_of_eq last) _ j
      rw [last]
      exact h
    have bound := coins.patterns (depth := k) _ nd (by simp) (bad i) (by
      intro v hv z w hz hw
      obtain ⟨j,_,rfl⟩ := List.mem_map.mp hv
      exact (forced z hz j).trans (forced w hw j).symm)
    rwa [List.length_map,List.length_finRange] at bound
  have bound := count_by_cover (ws := rs) (den := 2^k) (num := 1 * rs.length) (h := 1)
    (List.finRange m) (fun r => ∃ i, bad i r) bad
    (by rintro r ⟨i,h⟩; exact hits_of_witness (List.mem_finRange i) h)
    (fun i _ => each i)
  rwa [Nat.one_mul,List.length_finRange,Nat.one_mul] at bound

end Verity.Transfer.NandChain
