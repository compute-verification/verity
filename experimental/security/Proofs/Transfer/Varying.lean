module

public import security.Proofs.Transfer.Structural
public import security.Proofs.Transfer.Cone

/-! Fix the task input and vary only the challenges. A gate with
    a constant parent can only copy, negate or introduce a constant.
    Count the different new functions up to negation. Each one
    needs a gate with two varying parents. At a fixed challenge
    such a gate can never read a task bit directly. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer
open Verity Program Classical InputComplexity

variable {Z I J A D : Type} {C : CircuitDescription BitOp} {feed : C.Gate → I}
    {X : Z → I → Bool} {s g c k K : Nat}

noncomputable def varying (C : CircuitDescription BitOp) (feed : C.Gate → I)
    (X : Z → I → Bool) : List C.Gate :=
  C.computedGates.filter fun p => decide (∀ u ∈ C.sources p,
    ¬∀ z w, trace C feed X z u = trace C feed X w u)

/-- Find the first gate carrying a function in either polarity. -/
private theorem first [Nonempty I] (T : Z → Bool)
    (fresh : ∀ p (f : Bool → Bool), ¬∀ z, T z = f (X z p))
    (i : C.Gate) (pol : Bool) (agree : ∀ z, T z = (trace C feed X z i ^^ pol)) :
    ∃ p ∈ varying C feed X, ∃ b : Bool, ∀ z, T z = (trace C feed X z p ^^ b) := by
  induction i using (measure (fun p : C.Gate => p.val)).wf.induction generalizing pol with
  | h i ih =>
    by_cases hit : i ∈ varying C feed X
    · exact ⟨i,hit,pol,agree⟩
    have live : C.computed i = true := by
      apply Bool.eq_true_of_ne_false
      intro h
      exact fresh (feed i) (fun b => b ^^ pol)
        (fun z => (agree z).trans (congrArg (· ^^ pol) (C.evaluate_input _ _ _ h)))
    have miss : ∃ u ∈ C.sources i, ∀ z w, trace C feed X z u = trace C feed X w u := by
      apply byContradiction
      intro no
      exact hit (List.mem_filter.mpr ⟨List.mem_filter.mpr ⟨List.mem_finRange _,live⟩,
        decide_eq_true (fun u hu e => no ⟨u,hu,e⟩)⟩)
    obtain ⟨u,hu,constant⟩ := miss
    cases eq : C.gate i with
    | input => simp [CircuitDescription.computed,eq] at live
    | apply op args =>
      cases op
      let src (j : Fin 2) : C.Gate := (args j).castLE (Nat.le_of_lt i.isLt)
      have step (z) : T z =
          ((!(trace C feed X z (src 0) && trace C feed X z (src 1))) ^^ pol) := by
        have h := C.evaluate_correct BitOp.eval (X z ∘ feed) i
        simp only [CircuitDescription.correctAt,eq,BitOp.eval] at h
        rw [agree]
        exact congrArg (· ^^ pol) h
      have use (v : C.Gate) (prior : v.val < i.val)
          (eval : ∀ z, T z = ((!(trace C feed X z u && trace C feed X z v)) ^^ pol)) :
          ∃ p ∈ varying C feed X, ∃ b : Bool, ∀ z, T z = (trace C feed X z p ^^ b) := by
        by_cases high : ∀ z, trace C feed X z u = true
        · apply ih v prior (!pol)
          intro z
          simp [eval z,high]
        obtain ⟨w,hw⟩ := Classical.not_forall.mp high
        exact False.elim (fresh (Classical.ofNonempty : I) (fun _ => !pol)
          (fun z => by rw [eval,constant z w]; simp [show trace C feed X w u = false by
            exact Bool.eq_false_iff.mpr hw]))
      simp only [CircuitDescription.sources,eq,List.mem_ofFn] at hu
      obtain ⟨j,rfl⟩ := hu
      rcases (show j = 0 ∨ j = 1 by omega) with rfl|rfl
      · exact use (src 1) (args 1).isLt step
      exact use (src 0) (args 0).isLt (fun z => by rw [step,Bool.and_comm])

theorem varying.count [Nonempty I] (ids : List J) (nd : ids.Nodup) (pin : J → C.Gate)
    (fresh : ∀ i ∈ ids, ∀ p (f : Bool → Bool),
      ¬∀ z, trace C feed X z (pin i) = f (X z p))
    (distinct : ∀ i ∈ ids, ∀ j ∈ ids, ∀ b : Bool,
      (∀ z, trace C feed X z (pin i) = (trace C feed X z (pin j) ^^ b)) → i = j) :
    ids.length ≤ (varying C feed X).length := by
  have pick (i : {i // i ∈ ids}) := first (C := C) (feed := feed)
    (fun z => trace C feed X z (pin i.val)) (fresh _ i.property)
    (pin i.val) false (fun _ => by simp)
  let atGate (i : {i // i ∈ ids}) := (pick i).choose
  have inj : Function.Injective atGate := by
    intro i j eq
    obtain ⟨a,ha⟩ := (pick i).choose_spec.2
    obtain ⟨b,hb⟩ := (pick j).choose_spec.2
    refine Subtype.ext (distinct _ i.property _ j.property (b ^^ a) ?_)
    intro z
    rw [ha,hb,show (pick i).choose = (pick j).choose from eq]
    simp
  have subset : ids.attach.map atGate ⊆ varying C feed X := by
    intro i hi
    obtain ⟨p,_,rfl⟩ := List.mem_map.mp hi
    exact (pick p).choose_spec.1
  have uniq : (ids.attach.map atGate).Nodup := (Parents.attach_nd nd).map atGate (fun _ _ ne eq => ne (inj eq))
  simpa using uniq.length_le_of_subset subset

/-- Count direct inputs that stay constant as the challenge varies.
    The resulting list depends only on the circuit and this test. -/
theorem varying.support
    (room : C.computedGates.length ≤ (varying C feed X).length+s) :
    ∃ ins : List C.Gate, ins.length ≤ 2*s ∧
      ∀ p ∈ C.computedGates, ∀ u ∈ C.sources p, C.computed u = false →
        (∀ z w, X z (feed u) = X w (feed u)) → u ∈ ins := by
  let main := varying C feed X
  let other := C.computedGates.filter fun p => decide (p ∉ main)
  have len : main.length + other.length = C.computedGates.length := by
    have eq : main = C.computedGates.filter (fun p => decide (p ∈ main)) := by
      symm
      apply List.filter_congr
      intro p hp
      simp [main,varying,hp]
    rw [eq]
    unfold other
    generalize C.computedGates = l
    induction l with
    | nil => rfl
    | cons a l ih => by_cases h : a ∈ main <;> simp [h] at * <;> omega
  let ins := other.flatMap C.sources
  have price : ins.length ≤ 2*s := by
    have bound := Parents.source_count (C := C) other
    exact Nat.le_trans bound (Nat.mul_le_mul_left _ (by unfold main at len; omega))
  refine ⟨ins,price,?_⟩
  intro p hp u hu input constant
  by_cases m : p ∈ main
  · exfalso
    apply of_decide_eq_true (List.mem_filter.mp m).2 u hu
    intro z w
    unfold trace
    rw [C.evaluate_input _ _ _ input,C.evaluate_input _ _ _ input]
    exact constant z w
  exact List.mem_flatMap.mpr ⟨p,List.mem_filter.mpr ⟨hp,decide_eq_true m⟩,hu⟩

/-- Supply fixed challenge bits as literals. All task inputs consumed
    by any gate enter through at most twice the remaining gate count.
    All computations occupy one block, so this bounds external inputs. -/
theorem varying.whole (data : A → D → Bool) (layout : I → D)
    (split : ∀ p, (∀ z w, X z p = X w p) ∨ ∀ x y, data x (layout p) = data y (layout p))
    (room : C.computedGates.length ≤ (varying C feed X).length+s)
    (work : C.computedGates.length ≤ g) (localWork : g ≤ c)
    (localBits : 2*s ≤ k) (bits : 2*s ≤ K) :
    Low c k data (trace C (layout ∘ feed) data) g K := by
  obtain ⟨ins,price,cover⟩ := varying.support room
  refine Low.circuit C [(C.computedGates,ins)] work (layout ∘ feed) ?_ id (fun _ => rfl)
  refine ⟨by simp,by simpa using Nat.le_trans price bits,?_⟩
  intro b hb
  obtain rfl := List.mem_singleton.mp hb
  refine ⟨Nat.le_trans work localWork,Nat.le_trans price localBits,?_⟩
  intro p hp u hu
  by_cases ext : u ∈ C.computedGates
  · exact .inl ext
  have input : C.computed u = false := Bool.eq_false_iff.mpr fun h =>
    ext (List.mem_filter.mpr ⟨List.mem_finRange _,h⟩)
  rcases split (feed u) with fixed|free
  · exact .inr (.inl (cover _ hp _ hu input fixed))
  exact .inr (.inr ⟨input,free⟩)

/-- Hold the task input fixed for one test of the wiring. Mark every
    wire that stays constant as the challenge varies. Both parents of
    each counted gate are unmarked. Thus at most s gates in the cone
    can introduce a marked input. The resulting support works for all
    task inputs and all challenges, even outside the test. -/
theorem varying.selected {V Y : Type} {layout : C.Gate → I ⊕ V}
    (x : I → Bool) (coins : Z → V → Bool)
    (room : C.computedGates.length ≤ (varying C layout (fun z => Sum.elim x (coins z))).length+s)
    (out : Y → C.Gate) (ys : List Y) (all : ∀ y, y ∈ ys) :
    ∃ bs : List I, bs.length ≤ s + ys.length ∧
      ∀ (v : V → Bool) (a b : I → Bool), (∀ i ∈ bs, a i = b i) →
        C.evaluate BitOp.eval (Sum.elim a v ∘ layout) ∘ out =
        C.evaluate BitOp.eval (Sum.elim b v ∘ layout) ∘ out := by
  let test := fun z => Sum.elim x (coins z)
  let val := trace C layout test
  let mark (p : C.Gate) := decide (∀ z w, val z p = val w p)
  have closed (p) (hp : C.computed p = true) (src : ∀ u ∈ C.sources p, mark u = true) :
      mark p = true := by
    apply decide_eq_true
    intro z w
    unfold val trace
    rw [CircuitDescription.evaluate,CircuitDescription.evaluate]
    cases e : C.gate p with
    | input => simp [CircuitDescription.computed,e] at hp
    | apply op args =>
      apply congrArg (BitOp.eval op)
      funext j
      exact of_decide_eq_true (src _ (by rw [CircuitDescription.sources,e]
                                         exact List.mem_ofFn.mpr ⟨j,rfl⟩)) z w
  let touches := fun p => (C.sources p).any mark
  have complement : varying C layout test = C.computedGates.filter (fun p => decide (¬touches p = true)) := by
    apply List.filter_congr
    intro p _
    rw [Bool.eq_iff_iff]
    simp [touches,mark,val,List.any_eq_true]
  have bound : (C.computedGates.filter touches).length ≤ s := by
    have split := List.length_eq_countP_add_countP touches (l := C.computedGates)
    simp only [List.countP_eq_length_filter] at split
    rw [complement] at room
    omega
  obtain ⟨raw,len,agree⟩ := marked_cone mark closed layout (ys.map out)
  let left : I ⊕ V → Option I := Sum.elim some (fun _ => none)
  refine ⟨raw.filterMap left,Nat.le_trans (List.length_filterMap_le _ _) ?_,?_⟩
  · rw [List.length_map] at len
    exact Nat.le_trans len (Nat.add_le_add_right bound _)
  intro v a b same
  funext y
  refine agree (Sum.elim a v) (Sum.elim b v) ?_ ?_ _ (List.mem_map_of_mem (all y))
  · rintro (i|j) mem
    · exact same i (List.mem_filterMap.mpr ⟨_,mem,rfl⟩)
    · rfl
  intro p input no
  cases e : layout p with
  | inr => rfl
  | inl =>
    have yes : mark p = true := by
      apply decide_eq_true
      intro z w
      unfold val trace
      rw [C.evaluate_input _ _ _ input,C.evaluate_input _ _ _ input]
      simp [test,e]
    exact (Bool.noConfusion (yes.symm.trans no))

end Verity.Transfer
