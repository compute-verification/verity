import security.Proofs.Transfer.Reuse
import security.Proofs.Transfer.Projection

/-! Delete a first collection of checked wires before applying the
parent argument to a second collection. All counts are joint. -/
set_option autoImplicit false
namespace Verity.Transfer.Parents
open Verity Program Classical
variable {W I J R : Type} {X : W → I → Bool} {T : W → J → Bool} {E : W → Prop}

/-- A particularly small set of sufficient tests. When all targets are
low the other input ports can still take either of their observed values. -/
theorem probes_of_pulses [DecidableEq J]
    (pulse : ∀ i, ∃ w, E w ∧ ∀ j, T w j = decide (j = i))
    (lo hi : W) (low : E lo ∧ ∀ i, T lo i = false)
    (high : E hi ∧ ∀ i, T hi i = false)
    (ports : ∀ w, E w → ∀ u, X w u = X lo u ∨ X w u = X hi u) :
    Probes X T E := by
  have off i u w (hw : E w) : ∃ z, E z ∧ T z i = false ∧
      X z u = X w u ∧ ∀ j, T z j = false := by
    rcases ports w hw u with h|h
    · exact ⟨lo,low.1,low.2 i,h.symm,low.2⟩
    · exact ⟨hi,high.1,high.2 i,h.symm,high.2⟩
  have light i : ∃ w, E w ∧ T w i = true ∧ ∀ j, j = i ∨ T w j = false := by
    obtain ⟨w,hw,v⟩ := pulse i
    refine ⟨w,hw,by simp [v],fun j => ?_⟩
    by_cases h : j = i <;> simp [v,h]
  refine ⟨⟨?_,fun i j => ⟨lo,low.1,low.2 i,low.2 j⟩,?_,?_⟩,
    fun i j k => ⟨lo,low.1,low.2 i,low.2 j,low.2 k⟩,?_,?_⟩
  · intro i u
    obtain ⟨w,hw,on,_⟩ := light i
    obtain ⟨z,hz,h,eq,_⟩ := off i u w hw
    by_cases a : T w i = X w u
    · exact ⟨z,hz,by rw [eq,← a,on,h]; decide⟩
    · exact ⟨w,hw,a⟩
  · intro i j k
    obtain ⟨w,hw,on,h⟩ := light i
    exact ⟨w,hw,on,h j,h k⟩
  · rintro i u ⟨w,hw,z⟩
    obtain ⟨r,hr,h,e,_⟩ := off i u w hw
    exact ⟨r,hr,e.trans z,h⟩
  · intro i j k l
    obtain ⟨w,hw,on,h⟩ := light i
    exact ⟨w,hw,on,h j,h k,h l⟩
  · rintro i j u ⟨w,hw,one⟩
    obtain ⟨r,hr,h,e,h'⟩ := off i u w hw
    exact ⟨r,hr,h,h' j,e.trans one⟩

/-- The first vector consists of distinct functions, none a raw port.
The probes for the second vector may use a smaller family of draws. -/
theorem checkpoints [Nonempty I] {C : CircuitDescription BitOp}
    {A D : Type} {c k g K s q : Nat}
    (feed : C.Gate → I) (first : R → C.Gate) (last : J → C.Gate)
    (Rval : W → R → Bool) (ok : ∀ w, E w → trace C feed X w ∘ first = Rval w)
    (matchY : ∀ w, E w → trace C feed X w ∘ last = T w)
    (diff : ∀ i j, i ≠ j → ∃ w, E w ∧ Rval w i ≠ Rval w j)
    (raw : ∀ i u, ∃ w, E w ∧ Rval w i ≠ X w u)
    {F : W → Prop} (sub : ∀ w, F w → E w) (tests : Probes (Complexity.joint X Rval) T F)
    (rs : List R) (uniq : rs.Nodup) (js : List J) (nd : js.Nodup) (all : ∀ j, j ∈ js)
    (cap : C.computedGates.length ≤ rs.length+2*js.length+s)
    (hc : 1 ≤ c) (hk : 2 ≤ k) (read : Fin q → C.Gate)
    (draw : A → W) (good : A → Prop) (yes : ∀ x, good x → E (draw x))
    {data : A → D → Bool}
    (simple : Low c k data (fun x => Sum.elim
       (Complexity.joint X Rval (draw x)) (T (draw x))) g K) :
    rs.length+2*js.length ≤ C.computedGates.length ∧
    ∃ Y r, r ≤ 4*s+q ∧ Low c k data Y (g+r) (K+2*r) ∧
      ∀ x, good x → Y x = trace C feed X (draw x) ∘ read := by
  have inj : Function.Injective first := by
    intro i j h
    apply byContradiction
    intro ne
    obtain ⟨w,hw,no⟩ := diff i j ne
    rw [← ok w hw,Function.comp_apply,Function.comp_apply,h] at no
    exact no rfl
  have count : rs.length ≤ (used C first).length := by
    have distinct : (rs.map first).Nodup :=
      List.pairwise_map.mpr (uniq.imp (fun ne eq => ne (inj eq)))
    have inside : rs.map first ⊆ used C first := by
      intro g hg
      obtain ⟨i,_,rfl⟩ := List.mem_map.mp hg
      refine List.mem_filter.mpr ⟨List.mem_filter.mpr ⟨List.mem_finRange _,?_⟩,
        decide_eq_true ⟨i,rfl⟩⟩
      cases h : C.computed (first i) with
      | true => rfl
      | false =>
        obtain ⟨w,hw,bad⟩ := raw i (feed (first i))
        exact False.elim (bad ((congrFun (ok w hw) i).symm.trans
          (C.evaluate_input BitOp.eval (X w ∘ feed) _ h)))
    simpa using distinct.length_le_of_subset inside
  have len : (used C first).length ≤ C.computedGates.length := List.length_filter_le _ _
  obtain ⟨D',sz,f,r,eq⟩ := splice C feed first X Rval E ok id
  let bank := Complexity.joint X Rval
  have agree w hw : trace D' f bank w ∘ r = trace C feed X w := eq w hw
  have right w hw : trace D' f bank w ∘ (r ∘ last) = T w :=
    (congrArg (· ∘ last) (agree w hw)).trans (matchY w hw)
  have probes w hw := right w (sub w hw)
  obtain ⟨a⟩ := allocate (C := D') (feed := f) (pin := r ∘ last) tests.toTests probes
  have lower := (a.count js nd).1
  have room : D'.computedGates.length ≤ 2*js.length+s := by omega
  obtain ⟨Y,u,b,l,same⟩ := a.private_output tests probes js nd all room hc hk
    (r ∘ read) draw good simple (fun x hx => right (draw x) (yes x hx))
  exact ⟨by omega,Y,u,b,l,fun x hx => (same x hx).trans
    (congrArg (· ∘ read) (agree (draw x) (yes x hx)))⟩
end Verity.Transfer.Parents
