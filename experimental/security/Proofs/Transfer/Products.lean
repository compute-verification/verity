import security.Proofs.Transfer.Links


/-! A sufficient condition for the probe tests, for any simple graph.
The two endpoints of a product are distinct. A raw wire on the probe
family is a constant or depends on at most one effective coordinate.
This includes input bits fixed on a slice and their XOR masks. -/
set_option autoImplicit false
namespace Verity.Transfer.Parents
open Verity Classical
variable {W I J V : Type} {X : W → I → Bool} {T : W → J → Bool} {E : W → Prop}

theorem product_probes (u : W → V → Bool) (left right : J → V)
    (apart : ∀ i, left i ≠ right i)
    (distinct : ∀ i j, (left j = left i ∨ left j = right i) →
      (right j = left i ∨ right j = right i) → j = i)
    (product : ∀ w, E w → ∀ i, T w i = (u w (left i) && u w (right i)))
    (raw : ∀ _i : J, ∀ k, ∃ v, ∀ w z, E w → E z → u w v = u z v → X w k = X z k)
    (rich : ∀ a b d e f (r : V → Bool), ∃ w, E w ∧ u w a = r a ∧ u w b = r b ∧
      u w d = r d ∧ u w e = r e ∧ u w f = r f) :
    Probes X T E := by
  have zero (w : W) (h : E w) (i : J) (z : u w (left i) = false ∨ u w (right i) = false) :
      T w i = false := by
    rcases z with z|z <;> simp [product w h,z]
  have dark (i j k : J) : ∃ w, E w ∧ T w i = false ∧ T w j = false ∧ T w k = false := by
    obtain ⟨w,hw,a,b,c,_⟩ := rich (left i) (left j) (left k) (left k) (left k) (fun _ => false)
    exact ⟨w,hw,zero w hw i (.inl a),zero w hw j (.inl b),zero w hw k (.inl c)⟩
  have light (i j k l : J) : ∃ w, E w ∧ T w i = true ∧ (j=i ∨ T w j = false) ∧
      (k=i ∨ T w k = false) ∧ (l=i ∨ T w l = false) := by
    let r (v : V) := decide (v = left i ∨ v = right i)
    let pick (a) := if r (left a) then right a else left a
    have out (w : W) (hw : E w) (a : J) (h : u w (pick a) = r (pick a)) :
        a = i ∨ T w a = false := by
      unfold pick at h
      split at h
      · rename_i hl
        by_cases b : r (right a) = true
        · exact .inl (distinct i a (of_decide_eq_true hl) (of_decide_eq_true b))
        · exact .inr (zero w hw a (.inr (h.trans (Bool.eq_false_iff.mpr b))))
      · exact .inr (zero w hw a (.inl (h.trans (Bool.eq_false_iff.mpr ‹_›))))
    obtain ⟨w,hw,a,b,c,d,e⟩ := rich (left i) (right i) (pick j) (pick k) (pick l) r
    exact ⟨w,hw,by simp [product w hw,a,b,r],out w hw j c,out w hw k d,out w hw l e⟩
  have hold (i j : J) (k : I) (w : W) (h : E w) :
      ∃ z, E z ∧ T z i = false ∧ T z j = false ∧ X z k = X w k := by
    obtain ⟨v,same⟩ := raw i k
    let p (a) := if left a = v then right a else left a
    let f y := if y = v then u w v else false
    have off (z) (hz : E z) (a : J) (h : u z (p a) = f (p a)) : T z a = false := by
      unfold p at h
      split at h
      · rename_i eq
        exact zero z hz a (.inr (h.trans (ite_eq_right (fun e => apart a (eq.trans e.symm)))))
      · exact zero z hz a (.inl (h.trans (ite_eq_right ‹_›)))
    obtain ⟨z,hz,hv,hi,hj,_⟩ := rich v (p i) (p j) v v f
    exact ⟨z,hz,off z hz i hi,off z hz j hj,same z w hz h (hv.trans (by simp [f]))⟩
  refine ⟨⟨?_,?_,?_,?_⟩,dark,?_,?_⟩
  · intro i a
    obtain ⟨w,hw,on,_⟩ := light i i i i
    obtain ⟨z,hz,lo,_,eq⟩ := hold i i a w hw
    by_cases h : T w i = X w a
    · exact ⟨z,hz,by rw [eq,← h,on,lo]; decide⟩
    · exact ⟨w,hw,h⟩
  · intro i j
    obtain ⟨w,hw,hi,hj,_⟩ := dark i j i
    exact ⟨w,hw,hi,hj⟩
  · intro i j k
    obtain ⟨w,hw,hi,hj,hk,_⟩ := light i j k i
    exact ⟨w,hw,trivial,hi,hj,hk⟩
  · rintro i a ⟨w,hw,_,z⟩
    obtain ⟨u,hu,lo,_,eq⟩ := hold i i a w hw
    exact ⟨u,hu,eq.trans z,lo⟩
  · intro i j k l
    obtain ⟨w,h,hp⟩ := light i j k l
    exact ⟨w,h,trivial,hp⟩
  · rintro i j a ⟨w,hw,on⟩
    obtain ⟨u,hu,lo,lo',eq⟩ := hold i j a w hw
    exact ⟨u,hu,lo,lo',eq.trans on⟩

end Verity.Transfer.Parents
