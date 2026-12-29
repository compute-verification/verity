module

public import security.Proofs.Transfer.Links


/-! A sufficient condition for the probe tests, for any simple graph.
The two endpoints of a product are distinct. A raw wire on the probe
family is a constant or depends on at most one effective coordinate.
This includes input bits fixed on a slice and their XOR masks. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.Parents
open Verity Classical
variable {W I J V : Type} {X : W → I → Bool} {T : W → J → Bool} {E : W → Prop}

theorem local_product_probes (u : W → V → Bool) (left right : J → V)
    (apart : ∀ i, left i ≠ right i)
    (distinct : ∀ i j, (left j = left i ∨ left j = right i) →
      (right j = left i ∨ right j = right i) → j = i)
    (raw : ∀ _i : J, ∀ k, ∃ v, ∀ w z, E w → E z → u w v = u z v → X w k = X z k)
    (rich : ∀ a b d e f (js : List J), js.length = 4 → ∀ r : V → Bool,
      ∃ w, E w ∧ u w a = r a ∧ u w b = r b ∧ u w d = r d ∧ u w e = r e ∧ u w f = r f ∧
        ∀ i ∈ js, T w i = (u w (left i) && u w (right i))) :
    Probes X T E := by
  have zero (w : W) (i : J) (eq : T w i = (u w (left i) && u w (right i)))
      (z : u w (left i) = false ∨ u w (right i) = false) :
      T w i = false := by
    rcases z with z|z <;> simp [eq,z]
  have dark (i j k : J) : ∃ w, E w ∧ T w i = false ∧ T w j = false ∧ T w k = false := by
    obtain ⟨w,hw,a,b,c,_,_,ok⟩ := rich (left i) (left j) (left k) (left k) (left k)
      [i,j,k,k] rfl (fun _ => false)
    exact ⟨w,hw,zero w i (ok i (by simp)) (.inl a),zero w j (ok j (by simp)) (.inl b),zero w k (ok k (by simp)) (.inl c)⟩
  have light (i j k l : J) : ∃ w, E w ∧ T w i = true ∧ (j=i ∨ T w j = false) ∧
      (k=i ∨ T w k = false) ∧ (l=i ∨ T w l = false) := by
    let r (v : V) := decide (v = left i ∨ v = right i)
    let pick (a) := if r (left a) then right a else left a
    have out (w : W) (a : J) (eq : T w a = (u w (left a) && u w (right a)))
        (h : u w (pick a) = r (pick a)) :
        a = i ∨ T w a = false := by
      unfold pick at h
      split at h
      · rename_i hl
        by_cases b : r (right a) = true
        · exact .inl (distinct i a (of_decide_eq_true hl) (of_decide_eq_true b))
        · exact .inr (zero w a eq (.inr (h.trans (Bool.eq_false_iff.mpr b))))
      · exact .inr (zero w a eq (.inl (h.trans (Bool.eq_false_iff.mpr ‹_›))))
    obtain ⟨w,hw,a,b,c,d,e,ok⟩ := rich (left i) (right i) (pick j) (pick k) (pick l)
      [i,j,k,l] rfl r
    exact ⟨w,hw,by simp [ok i (by simp),a,b,r],
      out w j (ok j (by simp)) c,out w k (ok k (by simp)) d,out w l (ok l (by simp)) e⟩
  have hold (i j : J) (k : I) (w : W) (h : E w) :
      ∃ z, E z ∧ T z i = false ∧ T z j = false ∧ X z k = X w k := by
    obtain ⟨v,same⟩ := raw i k
    let p (a) := if left a = v then right a else left a
    let f y := if y = v then u w v else false
    have off (z) (a : J) (prod : T z a = (u z (left a) && u z (right a)))
        (h : u z (p a) = f (p a)) : T z a = false := by
      unfold p at h
      split at h
      · rename_i eq
        exact zero z a prod (.inr (h.trans (ite_eq_right (fun e => apart a (eq.trans e.symm)))))
      · exact zero z a prod (.inl (h.trans (ite_eq_right ‹_›)))
    obtain ⟨z,hz,hv,hi,hj,_,_,ok⟩ := rich v (p i) (p j) v v [i,j,j,j] rfl f
    exact ⟨z,hz,off z i (ok i (by simp)) hi,off z j (ok j (by simp)) hj,same z w hz h (hv.trans (by simp [f]))⟩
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

theorem product_probes (u : W → V → Bool) (left right : J → V)
    (apart : ∀ i, left i ≠ right i)
    (distinct : ∀ i j, (left j = left i ∨ left j = right i) →
      (right j = left i ∨ right j = right i) → j = i)
    (product : ∀ w, E w → ∀ i, T w i = (u w (left i) && u w (right i)))
    (raw : ∀ _i : J, ∀ k, ∃ v, ∀ w z, E w → E z → u w v = u z v → X w k = X z k)
    (rich : ∀ a b d e f (r : V → Bool), ∃ w, E w ∧ u w a = r a ∧ u w b = r b ∧
      u w d = r d ∧ u w e = r e ∧ u w f = r f) :
    Probes X T E := by
  apply local_product_probes u left right apart distinct raw
  intro a b d e f js _ r
  obtain ⟨w,h,ha,hb,hd,he,hf⟩ := rich a b d e f r
  exact ⟨w,h,ha,hb,hd,he,hf,fun i _ => product w h i⟩

end Verity.Transfer.Parents
