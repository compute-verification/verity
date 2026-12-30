module

public import security.Proofs.Transfer.Reuse
public import security.Proofs.Transfer.Projection

/-! Delete a first collection of checked wires before applying the
parent argument to a second collection. All counts are joint. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.Parents
open Verity Program Classical
variable {W I J R : Type} {X : W → I → Bool} {T : W → J → Bool} {E : W → Prop}

/-- The first vector consists of distinct functions, none a raw port.
The probes for the second vector may use a smaller family of draws. -/
theorem checkpoints [Nonempty I] {C : CircuitDescription BitOp}
    (feed : C.Gate → I) (first : R → C.Gate) (last : J → C.Gate)
    (Rval : W → R → Bool) (ok : ∀ w, E w → trace C feed X w ∘ first = Rval w)
    (matchY : ∀ w, E w → trace C feed X w ∘ last = T w)
    (diff : ∀ i j, i ≠ j → ∃ w, E w ∧ Rval w i ≠ Rval w j)
    (raw : ∀ i u, ∃ w, E w ∧ Rval w i ≠ X w u)
    {F : W → Prop} {pulse : J → W → Prop} (sub : ∀ w, F w → E w)
    (tests : Probes (Complexity.joint X Rval) T F pulse)
    (rs : List R) (uniq : rs.Nodup) (js : List J) (nd : js.Nodup) (all : ∀ j, j ∈ js)
    : rs.length+2*js.length ≤ C.computedGates.length ∧
    ∀ {A D : Type} {c k g K s q : Nat},
    C.computedGates.length ≤ rs.length+2*js.length+s →
    1 ≤ c → 2 ≤ k → ∀ (read : Fin q → C.Gate)
    (draw : A → W) (good : A → Prop) {data : A → D → Bool},
    (∀ x, good x → E (draw x)) →
    Low c k data (Complexity.joint (Complexity.joint X Rval) T ∘ draw) g K →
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
  refine ⟨by omega,?_⟩
  intro A D c k g K s q cap hc hk read draw good data yes simple
  have room : D'.computedGates.length ≤ 2*js.length+s := by omega
  obtain ⟨Y,u,b,l,same⟩ := a.private_output tests probes js nd all room hc hk
    (r ∘ read) draw good simple (fun x hx => right (draw x) (yes x hx))
  exact ⟨Y,u,b,l,fun x hx => (same x hx).trans
    (congrArg (· ∘ read) (agree (draw x) (yes x hx)))⟩
end Verity.Transfer.Parents
