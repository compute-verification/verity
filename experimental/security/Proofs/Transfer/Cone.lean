module

public import security.Proofs.Transfer.Projection

/-! If m answers need D different challenge inputs, even a completely
    shared NAND circuit must spend at least D-m gates combining them.
    Count the task inputs available to any other q outputs at the
    same time. No internal wire values have to be reported. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer
open Verity Program Classical
variable {C : CircuitDescription BitOp} {W I J V A : Type}

/-- G NANDs and p output wires can collectively depend on at most
    G+p different input bits, regardless of fan-out. -/
theorem cone (feed : C.Gate → I) (pins : List C.Gate) :
    ∃ inputs : List I, inputs.length ≤ C.computedGates.length + pins.length ∧
      ∀ x y : I → Bool, (∀ i ∈ inputs, x i = y i) →
      ∀ p ∈ pins, C.evaluate BitOp.eval (x ∘ feed) p =
        C.evaluate BitOp.eval (y ∘ feed) p := by
  let live := fun i : C.Gate => ∀ D : C.Gate → Prop, (∀ p ∈ pins, D p) →
    (∀ p, D p → ∀ u ∈ C.sources p, D u) → D i
  have root (p) (h : p ∈ pins) : live p := fun _ use _ => use p h
  have down (p) (h : live p) (u) (m : u ∈ C.sources p) : live u :=
    fun D use step => step p (h D use step) u m
  let all := (List.finRange C.size).filter fun p => decide (live p)
  let gates := all.filter C.computed
  let raw := all.filter fun p => !C.computed p
  have member (p) : p ∈ all ↔ live p := by simp [all]
  have subset : gates ⊆ C.computedGates := fun _ h =>
    List.mem_filter.mpr ⟨List.mem_finRange _,(List.mem_filter.mp h).2⟩
  have once : all.Nodup := (List.nodup_finRange _).filter _
  have onceG : gates.Nodup := once.filter _
  have bound : gates.length ≤ C.computedGates.length :=
    onceG.length_le_of_subset subset
  let parents := gates.flatMap C.sources
  have sub : all ⊆ pins ++ parents := by
    intro i hi
    have l := (member i).mp hi
    apply (l (fun p => live p ∧ p ∈ pins ++ parents) ?_ ?_).2
    · intro p hp
      exact ⟨root p hp,List.mem_append_left _ hp⟩
    intro p hp u hu
    have computed : C.computed p = true := by
      cases g : C.gate p with
      | input => simp [CircuitDescription.sources,g] at hu
      | apply op args => simp [CircuitDescription.computed,g]
    have inG : p ∈ gates := List.mem_filter.mpr ⟨(member p).mpr hp.1,computed⟩
    exact ⟨down p hp.1 u hu,List.mem_append_right _ (List.mem_flatMap.mpr ⟨p,inG,hu⟩)⟩
  have edges := once.length_le_of_subset sub
  have split : all.length = gates.length + raw.length := by
    simpa [gates,raw,List.countP_eq_length_filter] using
      List.length_eq_countP_add_countP C.computed (l := all)
  have count : parents.length ≤ 2*gates.length := Parents.source_count gates
  rw [List.length_append] at edges
  refine ⟨raw.map feed,by rw [List.length_map]; omega,?_⟩
  intro x y same
  have agree (p : C.Gate) (hp : live p) :
      C.evaluate BitOp.eval (x ∘ feed) p = C.evaluate BitOp.eval (y ∘ feed) p := by
    induction p using (measure (fun i : C.Gate => i.val)).wf.induction with
    | h p ih =>
      rw [CircuitDescription.evaluate,CircuitDescription.evaluate]
      cases g : C.gate p with
      | input =>
        exact same _ (List.mem_map.mpr ⟨p,List.mem_filter.mpr
          ⟨(member p).mpr hp,by simp [CircuitDescription.computed,g]⟩,rfl⟩)
      | apply op args =>
        apply congrArg (BitOp.eval op)
        funext k
        apply ih _ (args k).isLt
        exact down p hp _ (by rw [CircuitDescription.sources,g]; exact List.mem_ofFn.mpr ⟨k,rfl⟩)
  exact fun p h => agree p (root p h)

/-- How many external task bits can influence q additional outputs?
    On E every set of challenge positions that distinguishes draws
    requiring incompatible answers has size at least D. Task inputs
    are known in this test. The conclusion holds on every draw. -/
theorem cone_transfer {Y : Type} {D : Nat} {E : W → Prop}
    {X : W → I → Bool} {R : W → V → Bool} {check : W → (J → Bool) → Prop}
    (feed : C.Gate → I ⊕ V) (pin : J → C.Gate) (out : Y → C.Gate)
    (js : List J) (covers : ∀ j, j ∈ js) (ys : List Y) (every : ∀ y, y ∈ ys)
    (ok : ∀ w, E w → check w (trace C feed (Complexity.joint X R) w ∘ pin))
    (need : ∀ vs : List V, (∀ w z, E w → E z → X w = X z →
      (∀ v ∈ vs, R w v = R z v) → ∃ y, check w y ∧ check z y) → D ≤ vs.length) :
    ∃ bs : List I, D + bs.length ≤ C.computedGates.length + js.length + ys.length ∧
      ∀ (x y : I → Bool) (r : V → Bool), (∀ i ∈ bs, x i = y i) →
        C.evaluate BitOp.eval (Sum.elim x r ∘ feed) ∘ out =
          C.evaluate BitOp.eval (Sum.elim y r ∘ feed) ∘ out := by
  let left : I ⊕ V → Option I := Sum.elim some (fun _ => none)
  let right : I ⊕ V → Option V := Sum.elim (fun _ => none) some
  have split (l : List (I ⊕ V)) :
      (l.filterMap left).length + (l.filterMap right).length = l.length := by
    induction l with
    | nil => rfl
    | cons h l ih =>
      cases h <;> simp only [left,right,List.filterMap_cons,Sum.elim_inl,Sum.elim_inr,
        List.length_cons] at ih ⊢ <;> omega
  obtain ⟨l,len,apply⟩ := cone (C := C) feed (js.map pin ++ ys.map out)
  let Z := Complexity.joint X R
  have eq (w z : W) (a : ∀ i ∈ l.filterMap left, X w i = X z i)
      (b : ∀ v ∈ l.filterMap right, R w v = R z v) :
      ∀ p ∈ js.map pin ++ ys.map out, trace C feed Z w p = trace C feed Z z p := by
    apply apply (Z w) (Z z)
    rintro (i|v) m
    · exact a i (List.mem_filterMap.mpr ⟨_,m,rfl⟩)
    · exact b v (List.mem_filterMap.mpr ⟨_,m,rfl⟩)
  have use : D ≤ (l.filterMap right).length := by
    apply need
    intro w z u v h same
    have agree : trace C feed Z w ∘ pin = trace C feed Z z ∘ pin := by
      funext j
      exact eq w z (fun i _ => congrFun h i) same _ (List.mem_append_left _
        (List.mem_map_of_mem (covers j)))
    exact ⟨_,ok w u,agree.symm ▸ ok z v⟩
  rw [List.length_append,List.length_map,List.length_map] at len
  refine ⟨l.filterMap left,by have := split l; omega,?_⟩
  intro x y r same
  funext j
  refine apply _ _ ?_ _ (List.mem_append_right _ (List.mem_map_of_mem (every j)))
  rintro (i|v) m
  · exact same i (List.mem_filterMap.mpr ⟨_,m,rfl⟩)
  · rfl

end Verity.Transfer
