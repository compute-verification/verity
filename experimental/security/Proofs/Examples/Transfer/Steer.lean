import security.Proofs.Examples.Transfer.RowMasks

/-! Lift a change of six independent operand or bias bits to a change
    of at most six seed bits. Only the two cells used in the test have
    to see the prescribed change. Other cells can change arbitrarily. -/
set_option autoImplicit false
namespace Verity.Transfer.LongDot.Shared
open Verity Program Classical
variable {t m n b h : Nat}
    {code : Code m b} {port : Layout t m n h} {x : Bits h}
    {i j : Cell t m} {sel : Bool → Bool}

theorem steer
    (sep : ∀ s, code (axis i s) (sel s) = code (axis j s) (sel s) → axis i s = axis j s)
    (z : Seed t m n b) (w : Tape t m n) (l : List (Coin t m n))
    (same : ∀ v, v ∉ l → tape code port x z v = w v) :
    ∃ y : Seed t m n b, (∀ v, v ∉ l.map (project code sel) → z v = y v) ∧
      ∀ v, visible i j v → tape code port x y v = w v := by
  let diff v := tape code port x z v ≠ w v
  let change a := ∃ v, visible i j v ∧ project code sel v = a ∧ diff v
  let y (a) := z a ^^ decide (change a)
  have bit v (hv : visible i j v) : y (project code sel v) =
      (z (project code sel v) ^^ (tape code port x z v ^^ w v)) := by
    have iff : change (project code sel v) ↔ diff v :=
      ⟨by rintro ⟨r,hr,e,h⟩; exact injective code _ _ _ sep hr hv e ▸ h,
        fun h => ⟨v,hv,rfl,h⟩⟩
    have eq : decide (change (project code sel v)) = (tape code port x z v ^^ w v) := by
      rw [Bool.eq_iff_iff,decide_eq_true_eq,iff]
      simp [diff]
    exact congrArg (z (project code sel v) ^^ ·) eq
  have other (tile side a k) : y (tile,.inl (side,!(sel side),a,k)) =
      z (tile,.inl (side,!(sel side),a,k)) := by
    have no : ¬change (tile,.inl (side,!(sel side),a,k)) := by
      rintro ⟨⟨r,⟨s,v,p⟩|c⟩,_,eq,_⟩ <;> simp [project] at eq
      obtain ⟨_,rfl,e,_⟩ := eq
      simp at e
    simp [y,no]
  refine ⟨y,?_,?_⟩
  · intro a outside
    have no : ¬change a := by
      rintro ⟨v,_,rfl,ne⟩
      exact ne (same v (fun h => outside (List.mem_map_of_mem h)))
    simp [y,no]
  intro v hv
  have step := bit v hv
  rcases v with ⟨r,⟨s,a,k⟩|c⟩
  · have fixed := other r s (code a (!(sel s))) k
    cases sign : sel s <;>
      simp only [tape,applyMask,expand,project,sign,Bool.not_false,Bool.not_true,
        Sum.elim_inl] at step fixed ⊢ <;>
      rw [step,fixed]
    · exact (show ∀ a b c d : Bool, (a ^^ ((b ^^ (a ^^ (b ^^ c) ^^ d)) ^^ c)) = d by decide) _ _ _ _
    · exact (show ∀ a b c d : Bool, (a ^^ (b ^^ (c ^^ (a ^^ (b ^^ c) ^^ d)))) = d by decide) _ _ _ _
  simp [tape,applyMask,expand,project] at step ⊢
  exact step

theorem inside_tile (z y : Seed t m n b) (v : Coin t m n)
    (same : ∀ a, a.1 = v.1 → z a = y a) :
    tape code port x z v = tape code port x y v := by
  rcases v with ⟨r,⟨s,a,k⟩|c⟩ <;> simp [tape,applyMask,expand,same]

theorem pull {P : Tape t m n → Prop} {groups : List (Fin t)}
    (sep : ∀ s, code (axis i s) (sel s) = code (axis j s) (sel s) → axis i s = axis j s)
    (locality : ∀ z w : Tape t m n, (∀ v, visible i j v → z v = w v) → P z → P w)
    (test : LocalTest Prod.fst groups 6 P) :
    LocalTest Prod.fst groups 6 (fun z => P (tape code port x z)) := by
  obtain ⟨depends,l,len,sub,witness⟩ := test
  refine ⟨?_,l.map (project code sel),by simpa using len,?_,?_⟩
  · intro z y same
    exact depends _ _ (fun v hv => inside_tile _ _ _ (fun a ha => same a (by rwa [ha])))
  · intro a ha
    obtain ⟨v,hv,rfl⟩ := List.mem_map.mp ha
    exact sub _ hv
  intro z
  obtain ⟨w,unchanged,ok⟩ := witness (tape code port x z)
  obtain ⟨y,rest,agree⟩ := steer sep z w l unchanged
  exact ⟨y,rest,locality _ _ (fun v hv => (agree _ hv).symm) ok⟩

end Verity.Transfer.LongDot.Shared
