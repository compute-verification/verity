module

public import security.Proofs.Transfer.FixedGates
public import security.Proofs.Transfer.ParentInputs

/-! Direct readouts cost no gates. On any event where the computed gates
    are fixed, returning the full trace only needs literals and raw inputs. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer
open Verity Program InputComplexity Classical

variable {A V R I J W : Type} {C : CircuitDescription BitOp}
  {u : A → V → Bool} {coins : R → I → Bool}

namespace FixedGates

/-- A separate comparison per event. A direct output may depend on
    the task input even if every computed value agrees throughout E. -/
theorem literals (feed : C.Gate → (V ⊕ Bool) ⊕ I) (r : R) (E : A → Prop)
    (same : ∀ x y, E x → E y → ∀ p ∈ C.computedGates,
      trace C feed (inputs u coins) (x,r) p = trace C feed (inputs u coins) (y,r) p) :
    Reproducible (data u) ⟨0,0,0,0⟩ E (fun x => trace C feed (inputs u coins) (x,r)) := by
  let D : CircuitDescription BitOp :=
    {size := C.size,gate := fun _ => .input,outputCount := 0,output := Fin.elim0}
  have wire (p : C.Gate) :
      ∃ i, ∀ x, E x → data u x i = trace C feed (inputs u coins) (x,r) p := by
    cases e : C.computed p with
    | false =>
      refine ⟨Sum.elim id (fun j => .inr (coins r j)) (feed p),fun x _ => ?_⟩
      rw [trace,C.evaluate_input _ _ _ e]
      simp only [Function.comp_apply]
      cases feed p <;> rfl
    | true =>
      by_cases exists' : ∃ y, E y
      · obtain ⟨y,hy⟩ := exists'
        exact ⟨.inr (trace C feed (inputs u coins) (y,r) p),
          fun x hx => same y x hy hx _ (List.mem_filter.mpr ⟨List.mem_finRange _,e⟩)⟩
      exact ⟨.inr false,fun x hx => False.elim (exists' ⟨x,hx⟩)⟩
  let select (p) := (wire p).choose
  have empty : D.computedGates = [] := by simp [D,CircuitDescription.computedGates,CircuitDescription.computed]
  refine ⟨fun x => data u x ∘ select,⟨0,0,Nat.le_refl _,Nat.le_refl _,
    Low.circuit D [] (by simp [empty]) select (by simp [Blocks,empty]) id ?_⟩,?_⟩
  · exact fun x => funext fun p => D.evaluate_input _ _ _ rfl
  · exact fun x hx => funext fun p => (wire p).choose_spec x hx

end FixedGates

/-- If two runs have the same reported values, then equality on a
    fixed set of at most 2s stable inputs and all inputs varying over
    the probes suffices for equality at every computed gate. -/
theorem Parents.Allocation.support {X : W → I → Bool} {T : W → J → Bool}
    {F : W → Prop} {pulse : J → W → Prop} {pin : J → C.Gate} {feed : C.Gate → I} {s : Nat}
    (a : Parents.Allocation X T F C feed pin pulse)
    (tests : Parents.Probes X T F pulse) (ok : ∀ w, F w → trace C feed X w ∘ pin = T w)
    (js : List J) (nd : js.Nodup) (cap : C.computedGates.length ≤ 2*js.length+s) :
    ∃ ports : List I, ports.length ≤ 2*s ∧ ∀ w z,
      (∀ p, ((∀ y t, F y → F t → X y p = X t p) → p ∈ ports) → X w p = X z p) →
      trace C feed X w ∘ pin = trace C feed X z ∘ pin →
      ∀ i ∈ C.computedGates, trace C feed X w i = trace C feed X z i := by
  obtain ⟨ports,len,use⟩ := a.stable_inputs tests ok js nd cap
  refine ⟨ports.map feed,by simpa,?_⟩
  intro w z same checked i hi
  induction i using (measure (fun p : C.Gate => p.val)).wf.induction with
  | h i ih =>
    by_cases sel : ∃ j, i = pin j
    · obtain ⟨j,rfl⟩ := sel
      exact congrFun checked j
    unfold trace
    rw [CircuitDescription.evaluate,CircuitDescription.evaluate]
    cases e : C.gate i with
    | input =>
      have h := (List.mem_filter.mp hi).2
      simp [CircuitDescription.computed,e] at h
    | apply op args =>
      apply congrArg (BitOp.eval op)
      funext b
      let p : C.Gate := (args b).castLE (Nat.le_of_lt i.isLt)
      cases h : C.computed p with
      | true =>
        exact ih p (args b).isLt (List.mem_filter.mpr ⟨List.mem_finRange _,h⟩)
      | false =>
        change trace C feed X w p = trace C feed X z p
        have eq y : trace C feed X y p = X y (feed p) := C.evaluate_input _ _ _ h
        rw [eq,eq]
        apply same
        intro stable
        have edge : p ∈ C.sources i := by
          rw [CircuitDescription.sources,e]
          exact List.mem_ofFn.mpr ⟨b,rfl⟩
        exact List.mem_map_of_mem (use i hi (fun j e => sel ⟨j,e⟩) p edge (fun y t hy ht =>
          by rw [eq,eq,stable y t hy ht]))

end Verity.Transfer
