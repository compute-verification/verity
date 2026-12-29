module

public import security.Proofs.Transfer.ParentInputs
public import security.Proofs.Transfer.Whole

/-! Recover all wires on agreement, with no assumption on task inputs.
    Put the remaining gates in a single block. At a fixed seed the
    checked bits are literals. The probes can use different seeds. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.Parents
open Verity Program Classical InputComplexity
variable {W A I D J : Type} {C : CircuitDescription BitOp}
  {X : W → I → Bool} {T : W → J → Bool} {F : W → Prop}
  {feed : C.Gate → I} {pin : J → C.Gate} {pulse : J → W → Prop}
  {s c k B g K : Nat}

private theorem left_over (js : List J) (nd : js.Nodup)
    (out : ∀ j, C.computed (pin j) = true) (inj : Function.Injective pin)
    (cap : C.computedGates.length ≤ 2*js.length+s) :
    (C.computedGates.filter fun p => decide (¬∃ j, pin j = p)).length ≤ js.length+s := by
  let keep := C.computedGates.filter fun p => decide (¬∃ j, pin j = p)
  have uniq : (keep ++ js.map pin).Nodup := by
    refine List.nodup_append.mpr ⟨((List.nodup_finRange _).filter _).filter _,
      nd.map _ (fun _ _ ne e => ne (inj e)),?_⟩
    intro p hp q hq eq
    obtain ⟨j,_,rfl⟩ := List.mem_map.mp hq
    exact (of_decide_eq_true (List.mem_filter.mp hp).2) ⟨j,eq.symm⟩
  have sub : keep ++ js.map pin ⊆ C.computedGates := by
    intro p hp
    rcases List.mem_append.mp hp with h|h
    · exact (List.mem_filter.mp h).1
    obtain ⟨j,_,rfl⟩ := List.mem_map.mp h
    exact List.mem_filter.mpr ⟨List.mem_finRange _,out j⟩
  have := uniq.length_le_of_subset sub
  simp only [List.length_append,List.length_map,keep] at this
  omega

/-- A port can vary in two ways. Those fixed on the probes are bounded
    by 2s. Of the rest, only ports varying with the task input after
    choosing the seed enter the price B. -/
theorem Allocation.input_bound (a : Allocation X T F C feed pin pulse)
    (tests : Probes X T F pulse) (ok : ∀ w, F w → trace C feed X w ∘ pin = T w)
    (js : List J) (nd : js.Nodup) (cap : C.computedGates.length ≤ 2*js.length+s)
    (draw : A → W) (good : A → Prop) (target : J → Bool)
    (agree : ∀ x, good x → trace C feed X (draw x) ∘ pin = target)
    (extra : List I) (bound : extra.length ≤ B)
    (split : ∀ p, (∀ w z, F w → F z → X w p = X z p) ∨ p ∈ extra ∨
      ∀ x y, X (draw x) p = X (draw y) p)
    (hc : js.length+s ≤ c) (hk : 2*s+B ≤ k) :
    Reproducible (fun x => Sum.elim (X (draw x)) (id : Bool → Bool))
      ⟨c,k,js.length+s,2*s+B⟩ good (trace C feed X ∘ draw) := by
  obtain ⟨ports,len,use⟩ := a.stable_inputs tests ok js nd cap
  let keep (p) := decide (¬∃ j, pin j = p)
  let bank := fun x => Sum.elim (X (draw x)) (id : Bool → Bool)
  let source (p) : I ⊕ Bool :=
    if h : ∃ j, pin j = p then .inr (target h.choose) else .inl (feed p)
  let inputs := (ports.map feed ++ extra).map (Sum.inl (β := Bool))
  have cost : inputs.length ≤ 2*s+B := by simpa [inputs] using Nat.add_le_add len bound
  have size : (cut C keep).computedGates.length ≤ js.length+s := by
    rw [cut_gates]
    exact left_over js nd a.outputs a.distinct cap
  have low := Low.whole (cut C keep) bank source inputs (by
    intro i hi p hp raw
    rw [cut_gates] at hi
    obtain ⟨mem,held⟩ := List.mem_filter.mp hi
    change keep i = true at held
    change p ∈ (cut C keep).sources i at hp
    have e : p ∈ C.sources i := by
      cases g : C.gate i <;> simpa only [CircuitDescription.sources,cut,held,ite_true,g] using hp
    by_cases checked : ∃ j, pin j = p
    · exact .inr (by simp [source,checked,bank])
    have prim : C.computed p = false := by
      have inSet : keep p = true := decide_eq_true checked
      cases g : C.gate p <;> simp [CircuitDescription.computed,inSet,g] at raw ⊢
    rw [show source p = .inl (feed p) from dite_eq_right checked]
    rcases split (feed p) with stable|other|fixed
    · have h : p ∈ ports := use i mem
        (fun j eq => (of_decide_eq_true held) ⟨j,eq.symm⟩) p e (by
          intro w z hw hz
          exact (C.evaluate_input BitOp.eval (X w ∘ feed) _ prim).trans ((stable w z hw hz).trans
            (C.evaluate_input BitOp.eval (X z ∘ feed) _ prim).symm))
      exact .inl (List.mem_map_of_mem (List.mem_append_left _ (List.mem_map_of_mem h)))
    · exact .inl (List.mem_map_of_mem (List.mem_append_right _ other))
    · exact .inr fixed) size hc cost hk
  refine ⟨_,⟨_,_,Nat.le_refl _,Nat.le_refl _,low⟩,?_⟩
  intro x hx
  apply cut_eval C keep _ (C.evaluate_correct _ _)
  intro p raw
  change bank x (source p) = trace C feed X (draw x) p
  unfold source
  split
  · rename_i h
    exact (congrFun (agree x hx) h.choose).symm.trans
      (congrArg (trace C feed X (draw x)) h.choose_spec)
  next h =>
    have inSet : keep p = true := decide_eq_true h
    have prim : C.computed p = false := by
      cases g : C.gate p <;> simp [CircuitDescription.computed,inSet,g] at raw ⊢
    exact (C.evaluate_input BitOp.eval (X (draw x) ∘ feed) _ prim).symm

end Verity.Transfer.Parents
