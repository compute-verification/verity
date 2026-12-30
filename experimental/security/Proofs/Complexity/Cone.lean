module

public import security.Proofs.Complexity

/-! Input bounds for shared circuits of binary gates. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Complexity
open Classical

/-- Mark wires so that two marked parents imply a marked result.
    Each gate touching a marked parent contributes at most one more
    marked input to the cone. Unmarked inputs may be held fixed. -/
theorem markedInputs {Op : Nat → Type} {I : Type} {C : CircuitDescription Op}
    (eval : ∀ {n}, Op n → Bits n → Bool) (binary : ∀ {n}, Op n → n = 2)
    (mark : C.Gate → Bool)
    (closed : ∀ p, C.computed p = true → (∀ u ∈ C.sources p, mark u = true) → mark p = true)
    (feed : C.Gate → I) (pins : List C.Gate) :
    ∃ inputs : List I, inputs.length ≤
        (C.computedGates.filter fun p => (C.sources p).any mark).length + (pins.filter mark).length ∧
      ∀ x y : I → Bool, (∀ i ∈ inputs, x i = y i) →
      (∀ p, C.computed p = false → mark p = false → x (feed p) = y (feed p)) →
      ∀ p ∈ pins, C.evaluate eval (x ∘ feed) p =
        C.evaluate eval (y ∘ feed) p := by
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
  let touches (p : C.Gate) := (C.sources p).any mark
  have localCost (p) (hp : p ∈ gates) :
      ((C.sources p).filter mark).length ≤ (if mark p then 1 else 0) + (if touches p then 1 else 0) := by
    have marked := closed p (List.mem_filter.mp hp).2
    unfold touches
    cases e : C.gate p with
    | input => simp [CircuitDescription.sources,e]
    | apply op args =>
      cases binary op
      let u (j : Fin 2) : C.Gate := (args j).castLE (Nat.le_of_lt p.isLt)
      have two : C.sources p = [u 0,u 1] := by rw [CircuitDescription.sources,e]; rfl
      rw [two] at marked ⊢
      cases a : mark (u 0) <;> cases b : mark (u 1) <;> simp [a,b] at marked ⊢
      all_goals simp [marked]
  have cost (l : List C.Gate) (incl : l ⊆ gates) :
      ((l.flatMap C.sources).filter mark).length ≤ (l.filter mark).length + (l.filter touches).length := by
    induction l with
    | nil => simp
    | cons p l ih =>
      have head := localCost p (incl (by simp))
      have tail := ih (fun _ h => incl (List.mem_cons_of_mem _ h))
      rw [List.flatMap_cons,List.filter_append,List.length_append]
      have cons (f : C.Gate → Bool) :
          ((p::l).filter f).length = (if f p then 1 else 0) + (l.filter f).length := by
        cases e : f p <;> simp [e,Nat.add_comm]
      rw [cons mark,cons touches]
      omega
  have price := cost gates (fun _ h => h)
  have edges : (all.filter mark).length ≤ ((pins ++ parents).filter mark).length :=
    List.Nodup.length_le_of_subset (once.filter mark) (fun _ h => List.mem_filter.mpr
      ⟨sub (List.mem_filter.mp h).1,(List.mem_filter.mp h).2⟩)
  have split : (all.filter mark).length =
      (gates.filter mark).length + (raw.filter mark).length := by
    have eq := List.length_eq_countP_add_countP C.computed (l := all.filter mark)
    simpa [gates,raw,List.countP_eq_length_filter,List.filter_filter,Bool.and_comm] using eq
  rw [List.filter_append,List.length_append] at edges
  have used : (gates.filter touches).length ≤ (C.computedGates.filter touches).length :=
    List.Nodup.length_le_of_subset (onceG.filter touches) (fun _ h => List.mem_filter.mpr
      ⟨subset (List.mem_filter.mp h).1,(List.mem_filter.mp h).2⟩)
  refine ⟨(raw.filter mark).map feed,?_,?_⟩
  · rw [List.length_map]
    change _ ≤ (C.computedGates.filter touches).length + (pins.filter mark).length
    unfold parents at edges
    omega
  intro x y same free
  have agree (p : C.Gate) (hp : live p) :
      C.evaluate eval (x ∘ feed) p = C.evaluate eval (y ∘ feed) p := by
    induction p using (measure (fun i : C.Gate => i.val)).wf.induction with
    | h p ih =>
      rw [CircuitDescription.evaluate,CircuitDescription.evaluate]
      cases g : C.gate p with
      | input =>
        have input : C.computed p = false := by simp [CircuitDescription.computed,g]
        cases e : mark p with
        | false => exact free p input e
        | true =>
          have hr : p ∈ raw := List.mem_filter.mpr ⟨(member p).mpr hp,by simp [input]⟩
          exact same _ (List.mem_map.mpr ⟨p,List.mem_filter.mpr ⟨hr,e⟩,rfl⟩)
      | apply op args =>
        apply congrArg (eval op)
        funext k
        apply ih _ (args k).isLt
        exact down p hp _ (by rw [CircuitDescription.sources,g]; exact List.mem_ofFn.mpr ⟨k,rfl⟩)
  exact fun p h => agree p (root p h)

/-- If every output can vary while the public inputs stay fixed, at most
    one public input per binary gate is needed alongside the private wires.
    The same list works across the entire family. -/
theorem publicInputs {Op : Nat → Type} {R A I : Type} {m w : Nat}
    {eval : ∀ {n}, Op n → Bits n → Bool} (binary : ∀ {n}, Op n → n = 2)
    {E : R → Prop} {Z : R → A → Bool} {X : R → I → Bool} {Y : R → Bits m}
    (run : joint Z X ⟶[eval,E,w] Y)
    (varies : ∀ i, ∃ a b, E a ∧ E b ∧ X a = X b ∧ Y a i ≠ Y b i) :
    ∃ ports : List I, ports.length ≤ w ∧
      ∀ a b, E a → E b → Z a = Z b → (∀ i ∈ ports, X a i = X b i) → Y a = Y b := by
  obtain ⟨C,cost,feed,read,ok⟩ := run
  let val (r : R) := C.evaluate eval (joint Z X r ∘ feed)
  let mark (p : C.Gate) := decide (∀ a b, E a → E b → X a = X b → val a p = val b p)
  have closed (p) (hp : C.computed p = true) (src : ∀ u ∈ C.sources p, mark u = true) :
      mark p = true := by
    apply decide_eq_true
    intro a b ha hb same
    unfold val
    rw [CircuitDescription.evaluate,CircuitDescription.evaluate]
    cases e : C.gate p with
    | input => simp [CircuitDescription.computed,e] at hp
    | apply op args =>
      apply congrArg (eval op)
      funext j
      exact of_decide_eq_true (src _ (by rw [CircuitDescription.sources,e]
                                         exact List.mem_ofFn.mpr ⟨j,rfl⟩)) a b ha hb same
  let pins := (List.finRange m).map read
  have empty : pins.filter mark = [] := by
    apply List.filter_eq_nil_iff.mpr
    intro p hp yes
    obtain ⟨i,_,rfl⟩ := List.mem_map.mp hp
    obtain ⟨a,b,ha,hb,same,diff⟩ := varies i
    exact diff ((congrFun (ok a ha) i).symm.trans
      ((of_decide_eq_true yes a b ha hb same).trans (congrFun (ok b hb) i)))
  obtain ⟨xs,len,agree⟩ := markedInputs eval binary mark closed feed pins
  rw [empty,List.length_nil,Nat.add_zero] at len
  let right : A ⊕ I → Option I := Sum.elim (fun _ => none) some
  refine ⟨xs.filterMap right,Nat.le_trans (List.length_filterMap_le _ _)
    (Nat.le_trans len (Nat.le_trans (List.length_filter_le _ _) cost)),?_⟩
  intro a b ha hb saved same
  rw [← ok a ha,← ok b hb]
  funext i
  refine agree (joint Z X a) (joint Z X b) ?_ ?_ _ (List.mem_map_of_mem (List.mem_finRange i))
  · rintro (j|j) hj
    · exact congrFun saved j
    · exact same j (List.mem_filterMap.mpr ⟨_,hj,rfl⟩)
  intro p raw no
  cases port : feed p with
  | inl j => exact congrFun saved j
  | inr j =>
    have yes : mark p = true := by
      apply decide_eq_true
      intro u v _ _ h
      unfold val
      rw [C.evaluate_input _ _ _ raw,C.evaluate_input _ _ _ raw]
      simp [port,joint,h]
    exact Bool.noConfusion (yes.symm.trans no)

end Verity.Complexity
