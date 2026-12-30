module

public import security.Proofs.Complexity.Cone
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
  obtain ⟨xs,bound,ok⟩ := Complexity.markedInputs BitOp.eval
    (by intro n op; cases op; rfl) mark closed feed pins
  exact ⟨xs,Nat.le_trans bound (Nat.add_le_add_left (List.length_filter_le _ _) _),ok⟩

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
