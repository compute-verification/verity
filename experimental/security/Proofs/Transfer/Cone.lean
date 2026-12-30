module

public import security.Proofs.Transfer.Projection
public import security.Proofs.Transfer.Whole

/-! If m answers need D different challenge inputs, even a completely
    shared NAND circuit must spend at least D-m gates combining them.
    Count the task inputs available to any other q outputs at the
    same time. No internal wire values have to be reported. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer
open Verity Program Classical
variable {C : CircuitDescription BitOp} {W I J V A : Type}

/-- Mark wires so that two marked parents imply a marked result.
    Each gate touching a marked parent contributes at most one more
    marked input to the cone. Unmarked inputs may be held fixed. -/
theorem marked_cone (mark : C.Gate → Bool)
    (closed : ∀ p, C.computed p = true → (∀ u ∈ C.sources p, mark u = true) → mark p = true)
    (feed : C.Gate → I) (pins : List C.Gate) :
    ∃ inputs : List I, inputs.length ≤
        (C.computedGates.filter fun p => (C.sources p).any mark).length + pins.length ∧
      ∀ x y : I → Bool, (∀ i ∈ inputs, x i = y i) →
      (∀ p, C.computed p = false → mark p = false → x (feed p) = y (feed p)) →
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
      cases op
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
    have limit := List.length_filter_le mark pins
    change _ ≤ (C.computedGates.filter touches).length + pins.length
    unfold parents at edges
    omega
  intro x y same free
  have agree (p : C.Gate) (hp : live p) :
      C.evaluate BitOp.eval (x ∘ feed) p = C.evaluate BitOp.eval (y ∘ feed) p := by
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
        apply congrArg (BitOp.eval op)
        funext k
        apply ih _ (args k).isLt
        exact down p hp _ (by rw [CircuitDescription.sources,g]; exact List.mem_ofFn.mpr ⟨k,rfl⟩)
  exact fun p h => agree p (root p h)

/-- G NANDs and p output wires can collectively depend on at most
    G+p different input bits, regardless of fan-out. -/
theorem cone (feed : C.Gate → I) (pins : List C.Gate) :
    ∃ inputs : List I, inputs.length ≤ C.computedGates.length + pins.length ∧
      ∀ x y : I → Bool, (∀ i ∈ inputs, x i = y i) →
      ∀ p ∈ pins, C.evaluate BitOp.eval (x ∘ feed) p =
        C.evaluate BitOp.eval (y ∘ feed) p := by
  obtain ⟨bs,size,agree⟩ := marked_cone (C := C) (fun _ => true) (fun _ _ _ => rfl) feed pins
  exact ⟨bs,Nat.le_trans size (Nat.add_le_add_right (List.length_filter_le _ _) _),
    fun x y same => agree x y same (by simp)⟩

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

open InputComplexity in
/-- Hardwire the challenge. Replace all external positions outside
    the support of the readout by a constant, including those used by
    computations irrelevant to the selected outputs. -/
theorem cone_replay {Y : Type} {X : W → I → Bool} (lit : Bool → I) (constant : ∀ w b, X w (lit b) = b)
    (feed : C.Gate → I ⊕ V) (out : Y → C.Gate) (support : List I) (v : V → Bool)
    (stable : ∀ x y : I → Bool, (∀ i ∈ support, x i = y i) →
      C.evaluate BitOp.eval (Sum.elim x v ∘ feed) ∘ out =
      C.evaluate BitOp.eval (Sum.elim y v ∘ feed) ∘ out)
    {b : Cost} (work : C.computedGates.length ≤ b.cLoc) (total : C.computedGates.length ≤ b.cTot)
    (bits : support.length ≤ b.kLoc) (sum : support.length ≤ b.kTot) :
    Comm X (fun w => C.evaluate BitOp.eval (Sum.elim (X w) v ∘ feed) ∘ out) b := by
  let read (i : I) := if i ∈ support then i else lit false
  let f := Sum.elim read (lit ∘ v) ∘ feed
  have cover i : f i ∈ support ∨ ∀ w z, X w (f i) = X z (f i) := by
    unfold f
    simp only [Function.comp_apply]
    cases h : feed i with
    | inl j => by_cases k : j ∈ support <;> simp [read,k,constant]
    | inr j => simp [constant]
  have low := Low.whole C X f support (fun _ _ u _ _ => cover u)
    (Nat.le_refl _) work (Nat.le_refl _) bits
  have eq : (fun w => C.evaluate BitOp.eval (Sum.elim (X w) v ∘ feed) ∘ out) =
      fun w => trace C f X w ∘ out := by
    funext w
    rw [stable (X w) (X w ∘ read) (by intro i hi; simp [read,hi])]
    have same : Sum.elim (X w ∘ read) v ∘ feed = X w ∘ f := by
      funext i
      simp only [f,Function.comp_apply]
      cases feed i <;> simp [constant]
    rw [same]
    rfl
  rw [eq]
  exact ⟨_,_,total,sum,low.select out⟩

end Verity.Transfer
