module

public import security.Proofs.Communication

/-! External input bounds under arbitrary block placement. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer
open Verity Program InputComplexity Classical
variable {W I J : Type} {c k g K : Nat} {X : W → I → Bool} {Y : W → J → Bool}

/-- Across all outputs, gates consult at most K common inputs.
    Each selected output may also expose one raw input directly. -/
theorem Low.external (l : Low c k X Y g K) :
    ∃ base : List I, base.length ≤ K ∧
      ∀ js : List J, ∃ direct : List I, direct.length ≤ js.length ∧
        (∀ i ∈ direct, ∃ j ∈ js, ∀ x, Y x j = X x i) ∧
        ∀ x y, (∀ i ∈ base, X x i = X y i) → (∀ i ∈ direct, X x i = X y i) →
          ∀ j ∈ js, Y x j = Y y j := by
  induction l with
  | @circuit I J X Y g K C bs size feed blocks read ok =>
    obtain ⟨partition,price,inside⟩ := blocks
    let src := bs.flatMap Prod.snd
    refine ⟨src.map feed,by simpa [src,List.length_flatMap] using price,?_⟩
    intro js
    let raw := js.filter fun j => !(C.computed (read j))
    refine ⟨raw.map (feed ∘ read),by simpa using (show raw.length ≤ js.length from
      List.length_filter_le _ _),?_,?_⟩
    · intro p hp
      obtain ⟨j,hj,rfl⟩ := List.mem_map.mp hp
      obtain ⟨mem,h⟩ := List.mem_filter.mp hj
      refine ⟨j,mem,fun x => ?_⟩
      rw [← ok x]
      exact C.evaluate_input _ _ _ (by simpa using h)
    intro x y common output
    have eq (i : C.Gate) (live : C.computed i = true ∨ i ∈ src ∨ Baseline C X feed i) :
        C.evaluate BitOp.eval (X x ∘ feed) i = C.evaluate BitOp.eval (X y ∘ feed) i := by
      induction i using (measure (fun i : C.Gate => i.val)).wf.induction with
      | h i ih =>
        rw [CircuitDescription.evaluate,CircuitDescription.evaluate]
        cases e : C.gate i with
        | input =>
          have h := live.resolve_left (by simp [CircuitDescription.computed,e])
          exact h.elim (fun hx => common _ (List.mem_map_of_mem hx)) (fun base => base.2 x y)
        | apply op args =>
          apply congrArg (BitOp.eval op)
          funext p
          apply ih _ (args p).isLt
          let a : C.Gate := (args p).castLE (Nat.le_of_lt i.isLt)
          have mem : i ∈ C.computedGates := List.mem_filter.mpr ⟨List.mem_finRange _,
            by simp [CircuitDescription.computed,e]⟩
          obtain ⟨b,hb,hi⟩ := List.mem_flatMap.mp (partition.mem_iff.mpr mem)
          have used : a ∈ C.sources i := by
            rw [CircuitDescription.sources,e]
            exact List.mem_ofFn.mpr ⟨p,rfl⟩
          rcases (inside b hb).2.2 i hi a used with local'|external|base
          · exact .inl (List.mem_filter.mp (partition.mem_iff.mp
              (List.mem_flatMap.mpr ⟨b,hb,local'⟩))).2
          · exact .inr (.inl (List.mem_flatMap.mpr ⟨b,hb,external⟩))
          · exact .inr (.inr base)
    intro j hj
    rw [← ok x,← ok y]
    by_cases isGate : C.computed (read j) = true
    · exact eq _ (.inl isGate)
    have hj' : j ∈ raw := List.mem_filter.mpr ⟨hj,by simp [isGate]⟩
    have h := output _ (List.mem_map_of_mem hj')
    have e : C.computed (read j) = false := by simpa using isGate
    exact (C.evaluate_input BitOp.eval (X x ∘ feed) _ e).trans
      (h.trans (C.evaluate_input BitOp.eval (X y ∘ feed) _ e).symm)
  | seq _ _ left right =>
    obtain ⟨first,cost₁,a⟩ := left
    obtain ⟨middle,cost₂,b⟩ := right
    obtain ⟨also,size,_,c⟩ := a middle
    refine ⟨first ++ also,by rw [List.length_append]; omega,?_⟩
    intro js
    obtain ⟨ports,count,middleOut,combine⟩ := b js
    obtain ⟨direct,length,initialOut,read⟩ := a ports
    refine ⟨direct,by omega,?_,?_⟩
    · intro i hi
      obtain ⟨p,hp,eq⟩ := initialOut i hi
      obtain ⟨j,hj,out⟩ := middleOut p hp
      exact ⟨j,hj,fun x => (out x).trans (eq x)⟩
    intro x y shared selected
    have same := fun i hi => shared i (List.mem_append_left also hi)
    exact combine x y (c x y same (fun i hi => shared i (List.mem_append_right first hi)))
      (read x y same selected)

theorem Low.support (l : Low c k X Y g K) (js : List J) :
    ∃ is : List I, is.length ≤ K + js.length ∧
      ∀ x y, (∀ i ∈ is, X x i = X y i) → ∀ j ∈ js, Y x j = Y y j := by
  obtain ⟨base,sz,rest⟩ := l.external
  obtain ⟨direct,len,_,h⟩ := rest js
  exact ⟨base ++ direct,by rw [List.length_append]; omega,fun x y same =>
    h x y (fun i hi => same i (List.mem_append_left _ hi))
      (fun i hi => same i (List.mem_append_right _ hi))⟩

end Verity.Transfer
