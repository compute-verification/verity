import security.Proofs.Examples.Transfer.LongPair
import security.Proofs.Transfer.LocalTests

/-! Every test reads at most two matrix instances. Six specified coin
    changes suffice, regardless of the length of either dot product. -/
set_option autoImplicit false
namespace Verity.Transfer.LongDot
open Verity Program FullHash Classical
variable {t m n : Nat}

private theorem rest (z : Tape t m n) (i : Cell t m) (k : Fin n) (x l r : Bool)
    (v : Coin t m n) (hv : v ∉ positions i k) :
    z v = setPair (atState z i k x) i k l r v := by
  simp [positions] at hv
  simp [setPair,atState,hv]

private theorem earlier (z : Tape t m n) (i : Cell t m) (a b : Slot n)
    (lt : a.1.val < b.1.val) (pol : Bool) :
    ∃ w : Tape t m n, (∀ v, v ∉ positions i b.1 → z v = w v) ∧
      value w i a = (value w i b ^^ pol) := by
  obtain ⟨x,hx⟩ := varying b.2
  obtain ⟨p,hp⟩ := hx (value (atState z i b.1 x) i a ^^ pol)
  refine ⟨_,rest z i b.1 x true (!p),?_⟩
  rw [previous _ _ _ _ _ a lt,realize]
  simp [hp]

private theorem within (z : Tape t m n) (i : Cell t m) (a b : Slot n) (ne : a ≠ b) (pol : Bool) :
    ∃ w : Tape t m n, (∀ v, v ∉ positions i a.1 ++ positions i b.1 → z v = w v) ∧
      value w i a = (value w i b ^^ pol) := by
  by_cases ha : a.1.val < b.1.val
  · obtain ⟨w,h,yes⟩ := earlier z i a b ha pol
    exact ⟨w,fun v hv => h v (fun e => hv (List.mem_append_right _ e)),yes⟩
  by_cases hb : b.1.val < a.1.val
  · obtain ⟨w,h,yes⟩ := earlier z i b a hb pol
    exact ⟨w,fun v hv => h v (fun e => hv (List.mem_append_left _ e)),by rw [yes]; simp⟩
  have eq : a.1 = b.1 := Fin.ext (by omega)
  obtain ⟨x,p,hp⟩ := separate a.2 b.2 (fun h => ne (Prod.ext eq h)) pol
  refine ⟨_,fun v hv => rest z i a.1 x true (!p) v
    (fun e => hv (List.mem_append_left _ e)),?_⟩
  rw [realize,eq,realize]
  simpa using hp

theorem different (i j : Cell t m) (a b : Slot n) (ne : (i,a) ≠ (j,b)) :
    LocalTest Prod.fst [i.1,j.1] 6 (fun z => table z (i,a) ≠ table z (j,b)) := by
  constructor
  · intro z w h
    change value z i a ≠ value z j b → value w i a ≠ value w j b
    rw [inside (w := w) i a (fun v hv => h v (by simp [hv])),
      inside (w := w) j b (fun v hv => h v (by simp [hv]))]
    exact id
  refine ⟨positions i a.1 ++ positions j b.1,by simp [positions],?_,?_⟩
  · simp [positions,bias,left,right]
  intro z
  by_cases eq : i = j
  · subst j
    obtain ⟨w,rest,h⟩ := within z i a b (fun h => ne (Prod.ext rfl h)) true
    exact ⟨w,rest,by change value w i a ≠ value w i b; rw [h]; simp⟩
  obtain ⟨w,h,x,y⟩ := joint i j eq a b true false z
  exact ⟨w,h,by change value w i a ≠ value w j b; simp [x,y]⟩

theorem equal (i : Cell t m) (a b : Slot n) (ne : a ≠ b) :
    LocalTest Prod.fst [i.1,i.1] 6 (fun z => table z (i,a) = table z (i,b)) := by
  constructor
  · intro z w h
    simp only [table,inside (z := z) (w := w) i a (fun v hv => h v (by simp [hv])),
      inside (z := z) (w := w) i b (fun v hv => h v (by simp [hv]))]
    exact id
  refine ⟨positions i a.1 ++ positions i b.1,by simp [positions],
    by simp [positions,bias,left,right],?_⟩
  intro z
  obtain ⟨w,h,e⟩ := within z i a b ne false
  exact ⟨w,h,by simpa only [table,Bool.xor_false] using e⟩

theorem zeros (i j : Cell t m) (ne : i ≠ j) (a b : Slot n) :
    LocalTest Prod.fst [i.1,j.1] 6
      (fun z => table z (i,a) = false ∧ table z (j,b) = false) := by
  constructor
  · intro z w h
    simp only [table,inside (z := z) (w := w) i a (fun v hv => h v (by simp [hv])),
      inside (z := z) (w := w) j b (fun v hv => h v (by simp [hv]))]
    exact id
  exact ⟨positions i a.1 ++ positions j b.1,by simp [positions],
    by simp [positions,bias,left,right],joint i j ne a b false false⟩

theorem force_value (i : Cell t m) (a : Slot n) (b : Bool) (z : Tape t m n) :
    ∃ w : Tape t m n, (∀ v, v ∉ positions i a.1 → z v = w v) ∧ table w (i,a) ≠ b := by
  obtain ⟨x,hx⟩ := varying a.2
  obtain ⟨p,hp⟩ := hx (!b)
  exact ⟨_,rest z i a.1 x true (!p),by simp only [table]; rw [realize]; simp [hp]⟩

theorem constant (i : Cell t m) (a : Slot n) (b : Bool) :
    LocalTest Prod.fst [i.1] 6 (fun z => table z (i,a) ≠ b) := by
  constructor
  · intro z w h
    simp only [table]
    rw [inside (z := z) (w := w) i a (fun v hv => h v (by simp [hv]))]
    exact id
  refine ⟨positions i a.1,by simp [positions],by simp [positions,bias,left,right],force_value i a b⟩

theorem single (i : Cell t m) (a : Slot n) (v : Coin t m n) (f : Bool → Bool) :
    LocalTest Prod.fst [i.1,v.1] 6 (fun z => table z (i,a) ≠ f (z v)) := by
  constructor
  · intro z w h
    simp only [table]
    rw [inside (z := z) (w := w) i a (fun r hr => h r (by simp [hr])),h v (by simp)]
    exact id
  refine ⟨positions i a.1,by simp [positions],by simp [positions,bias,left,right],?_⟩
  intro z
  obtain ⟨x,hx⟩ := varying a.2
  by_cases eq : v = right i a.1
  · subst v
    obtain ⟨p,hp⟩ := hx (!(f true))
    refine ⟨_,rest z i a.1 x (!p) true,?_⟩
    simp only [table]; rw [realize]
    simp [hp,setPair,left,right]
  have val (p : Bool) :
      setPair (atState z i a.1 x) i a.1 true (!p) v =
      setPair (atState z i a.1 x) i a.1 true false v := by simp [setPair,eq]
  obtain ⟨p,hp⟩ := hx (!(f (setPair (atState z i a.1 x) i a.1 true false v)))
  refine ⟨_,rest z i a.1 x true (!p),?_⟩
  simp only [table]; rw [realize,val]
  simp [hp]

end Verity.Transfer.LongDot
