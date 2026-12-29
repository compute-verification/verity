import security.Proofs.Communication

/-! External input bounds under arbitrary block placement. -/
set_option autoImplicit false
namespace Verity.Transfer
open Verity Program InputComplexity Classical
variable {W I J : Type} {c k g K : Nat} {X : W → I → Bool} {Y : W → J → Bool}

/-- Across all outputs, gates consult at most K common inputs.
    Each selected output may also expose one raw input directly. -/
theorem Low.external (l : Low c k X Y g K) :
    ∃ base : List I, base.length ≤ K ∧
      ∀ js : List J, ∃ direct : List I, direct.length ≤ js.length ∧
        ∀ x y, (∀ i ∈ base, X x i = X y i) → (∀ i ∈ direct, X x i = X y i) →
          ∀ j ∈ js, Y x j = Y y j := by
  induction l with
  | @circuit I J X Y g K C bs size feed blocks read ok =>
    obtain ⟨partition,price,inside⟩ := blocks
    let src := bs.flatMap Prod.snd
    refine ⟨src.map feed,by simpa [src,List.length_flatMap] using price,?_⟩
    intro js
    refine ⟨js.map (feed ∘ read),by simp,?_⟩
    intro x y common output
    have same (p) (hp : p ∈ src ++ js.map read) : X x (feed p) = X y (feed p) := by
      rcases List.mem_append.mp hp with h|h
      · exact common _ (List.mem_map_of_mem h)
      obtain ⟨j,hj,rfl⟩ := List.mem_map.mp h
      exact output _ (List.mem_map_of_mem hj)
    have eq (i : C.Gate) (live : C.computed i = true ∨ i ∈ src ++ js.map read ∨ Baseline C X feed i) :
        C.evaluate BitOp.eval (X x ∘ feed) i = C.evaluate BitOp.eval (X y ∘ feed) i := by
      induction i using (measure (fun i : C.Gate => i.val)).wf.induction with
      | h i ih =>
        rw [CircuitDescription.evaluate,CircuitDescription.evaluate]
        cases e : C.gate i with
        | input =>
          have h := live.resolve_left (by simp [CircuitDescription.computed,e])
          exact h.elim (fun hx => same _ hx) (fun base => base.2 x y)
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
          · exact .inr (.inl (List.mem_append_left _ (List.mem_flatMap.mpr ⟨b,hb,external⟩)))
          · exact .inr (.inr base)
    intro j hj
    rw [← ok x,← ok y]
    exact eq _ (.inr (.inl (List.mem_append_right _ (List.mem_map_of_mem hj))))
  | seq _ _ left right =>
    obtain ⟨first,cost₁,a⟩ := left
    obtain ⟨middle,cost₂,b⟩ := right
    obtain ⟨also,size,c⟩ := a middle
    refine ⟨first ++ also,by rw [List.length_append]; omega,?_⟩
    intro js
    obtain ⟨ports,count,combine⟩ := b js
    obtain ⟨direct,length,read⟩ := a ports
    refine ⟨direct,by omega,?_⟩
    intro x y shared selected
    have same := fun i hi => shared i (List.mem_append_left also hi)
    exact combine x y (c x y same (fun i hi => shared i (List.mem_append_right first hi)))
      (read x y same selected)

theorem Low.support (l : Low c k X Y g K) (js : List J) :
    ∃ is : List I, is.length ≤ K + js.length ∧
      ∀ x y, (∀ i ∈ is, X x i = X y i) → ∀ j ∈ js, Y x j = Y y j := by
  obtain ⟨base,sz,rest⟩ := l.external
  obtain ⟨direct,len,h⟩ := rest js
  exact ⟨base ++ direct,by rw [List.length_append]; omega,fun x y same =>
    h x y (fun i hi => same i (List.mem_append_left _ hi))
      (fun i hi => same i (List.mem_append_right _ hi))⟩

end Verity.Transfer
