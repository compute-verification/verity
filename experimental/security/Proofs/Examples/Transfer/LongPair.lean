module

public import security.Proofs.Examples.Transfer.LongDot

/-! Prescribe a report bit in each of two distinct cells. A shared
    endpoint can be set high for both products. After choosing the
    operands, each bias fixes the corresponding accumulator. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.LongDot
open Verity Program FullHash Classical
variable {t m n : Nat}

private theorem products (i j : Cell t m) (ne : i ≠ j) (k l : Fin n)
    (p q : Bool) (z : Tape t m n) :
    ∃ w : Tape t m n, (∀ v, v ∉ positions i k ++ positions j l → z v = w v) ∧
      prod w i k = p ∧ prod w j l = q := by
  have aux (a b c d : Bool) (ab : (!(a && b)) = p) (cd : (!(c && d)) = q)
      (hl : left i k = left j l → a = c) (hr : right i k = right j l → b = d) :
      ∃ w : Tape t m n, (∀ v, v ∉ positions i k ++ positions j l → z v = w v) ∧
        prod w i k = p ∧ prod w j l = q := by
    let w := setPair (setPair z i k a b) j l c d
    have lr (i j : Cell t m) (k l : Fin n) : left i k ≠ right j l := by simp [left,right]
    have h₁ : w (left i k) = a := by
      by_cases eq : left i k = left j l <;> simp [w,setPair,eq,lr,fun h => hl h]
    have h₂ : w (right i k) = b := by
      by_cases eq : right i k = right j l
      · simp [w,setPair,eq,Ne.symm (lr j j l l),hr eq]
      simp [w,setPair,eq,Ne.symm (lr j i l k),Ne.symm (lr i i k k)]
    refine ⟨w,?_,by rw [prod,h₁,h₂,ab],by simpa [w,prod,setPair,Ne.symm (lr j j l l)] using cd⟩
    intro v hv
    simp [positions] at hv
    simp [w,setPair,hv]
  by_cases eq : left i k = left j l
  · have diff : right i k ≠ right j l := by
      intro same
      simp only [left,right,Prod.mk.injEq,Sum.inl.injEq] at eq same
      exact ne (Prod.ext eq.1 (Prod.ext eq.2.2.1 same.2.2.1))
    exact aux true (!p) true (!q) (by simp) (by simp) (fun _ => rfl) (fun h => (diff h).elim)
  exact aux (!p) true (!q) true (by simp) (by simp) (fun h => (eq h).elim) (fun _ => rfl)

theorem joint (i j : Cell t m) (ne : i ≠ j) (a b : Slot n) (u v : Bool) (z : Tape t m n) :
    ∃ w : Tape t m n, (∀ r, r ∉ positions i a.1 ++ positions j b.1 → z r = w r) ∧
      value w i a = u ∧ value w j b = v := by
  obtain ⟨x,hx⟩ := varying a.2
  obtain ⟨y,hy⟩ := varying b.2
  obtain ⟨p,hp⟩ := hx u
  obtain ⟨q,hq⟩ := hy v
  obtain ⟨w,rest,h₁,h₂⟩ := products i j ne a.1 b.1 p q z
  let w' := atState (atState w i a.1 x) j b.1 y
  have sides (r : Cell t m) (k : Fin n) :
      w' (left r k) = w (left r k) ∧ w' (right r k) = w (right r k) := by
    simp [w',atState,left,right,bias]
  have same (r : Cell t m) (k : Fin n) : prod w' r k = prod w r k := by
    simp [prod,(sides r k).1,(sides r k).2]
  have old : sum (atState w i a.1 x) j b.1.val = sum w j b.1.val :=
    sum_eq _ (fun _ _ => by simp [atState,bias,left,right])
  have diff : bias (n := n) i ≠ bias j := fun h => ne
    (by simp [bias] at h; exact Prod.ext h.1 h.2)
  have state₁ : state w' i a.1.val = x := by
    rw [state,sum_eq _ (fun k _ => sides i k)]
    simp [w',atState,diff]
  have state₂ : state w' j b.1.val = y := by
    rw [state,sum_eq _ (fun k _ => sides j k)]
    simp [w',atState,old]
  refine ⟨w',?_,by rw [value,state₁,same,h₁,hp],by rw [value,state₂,same,h₂,hq]⟩
  intro r hr
  rw [rest r hr]
  simp [positions] at hr
  simp [w',atState,hr]

end Verity.Transfer.LongDot
