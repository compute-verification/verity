module

public import security.Proofs.Communication
public import security.Proofs.Transfer.Finite

/-! Lower bounds on communication from the outputs visible in one block.
    The inputs to a block may themselves be arbitrary functions of the
    entire draw. Their values determine every gate in the block. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer
open Verity Program Classical

variable {W I O J : Type} {X : W → I → Bool} {Y : W → O → Bool}
  {c k g K : Nat} {T : W → J → Bool} {E : W → Prop}

/-- A block's incoming wires determine its outputs, even when two blocks
    import wires from one another at different points in the circuit. -/
theorem Blocks.local_values {C : CircuitDescription BitOp} {feed : C.Gate → I}
    {bs : List (Block C)} (blocks : Blocks C bs c k K X feed)
    {b : Block C} (mem : b ∈ bs) (x y : W) (i : C.Gate) (inside : i ∈ b.1)
    (same : ∀ p ∈ b.2, p.val < i.val → C.evaluate BitOp.eval (X x ∘ feed) p = C.evaluate BitOp.eval (X y ∘ feed) p) :
    C.evaluate BitOp.eval (X x ∘ feed) i = C.evaluate BitOp.eval (X y ∘ feed) i := by
  induction i using (measure (fun g : C.Gate => g.val)).wf.induction with
  | h i ih =>
    rw [CircuitDescription.evaluate,CircuitDescription.evaluate]
    cases h : C.gate i with
    | input =>
      have flag := (List.mem_filter.mp (blocks.1.mem_iff.mp
        (List.mem_flatMap.mpr ⟨b,mem,inside⟩))).2
      simp [CircuitDescription.computed,h] at flag
    | apply op args =>
      apply congrArg (BitOp.eval op)
      funext p
      let a : C.Gate := (args p).castLE (Nat.le_of_lt i.isLt)
      have src : a ∈ C.sources i := by
        rw [CircuitDescription.sources,h]
        exact List.mem_ofFn.mpr ⟨p,rfl⟩
      rcases (blocks.2.2 b mem).2.2 i inside a src with old|arg|base
      · exact ih _ (args p).isLt old (fun g h lt => same g h (Nat.lt_trans lt (args p).isLt))
      · exact same a arg (args p).isLt
      exact (C.evaluate_input BitOp.eval (X x ∘ feed) a base.1).trans
        ((base.2 x y).trans (C.evaluate_input BitOp.eval (X y ∘ feed) a base.1).symm)

theorem earliest {α : Type} (f : α → Nat) (P : α → Prop) (a : α) (ha : P a) :
    ∃ i, P i ∧ ∀ j, f j < f i → ¬P j := by
  induction a using (measure f).wf.induction with
  | h a ih =>
    by_cases earlier : ∃ j, f j < f a ∧ P j
    · obtain ⟨j,lt,hj⟩ := earlier
      exact ih j lt hj
    exact ⟨a,ha,fun j lt hj => earlier ⟨j,lt,hj⟩⟩

/-- Assign each requested property of a bit to its first appearance.
    The imports available before that gate do not have the property.
    A local lower bound for any such block then adds across the circuit
    and across sequential composition. -/
theorem Low.first_imports (cheap : Low c k X Y g K)
    (ids : List J) (nd : ids.Nodup) (has : J → (W → Bool) → Prop)
    (given : ∀ j ∈ ids, ∃ p, has j (fun w => Y w p))
    (new : ∀ j ∈ ids, ∀ p, ¬has j (fun w => X w p))
    (price : Nat)
    (localBound : ∀ js : List J, js.Nodup → js ⊆ ids →
      ∀ imports : List (W → Bool), imports.length ≤ k →
      (∀ j ∈ js, ∃ l : List (W → Bool), l.Sublist imports ∧ (∀ f ∈ l, ¬has j f) ∧
        ∃ bit, has j bit ∧ ∀ x y, (∀ f ∈ l, f x = f y) → bit x = bit y) →
      price*js.length ≤ imports.length) :
    price*ids.length ≤ K := by
  induction cheap generalizing ids with
  | @circuit I O X Y g K C bs size feed blocks read ok =>
    let v (p : C.Gate) w := C.evaluate BitOp.eval (X w ∘ feed) p
    let owns (b : Block C) (j : J) := ∃ i ∈ b.1, has j (v i) ∧
      ∀ p : C.Gate, p.val < i.val → ¬has j (v p)
    have covers (j) (hj : j ∈ ids) : ∃ b ∈ bs, owns b j := by
      obtain ⟨p,eq⟩ := given _ hj
      have hit : has j (v (read p)) := by
        rw [show v (read p) = fun w => Y w p from funext fun w => congrFun (ok w) p]
        exact eq
      obtain ⟨i,h,minimal⟩ := earliest Fin.val (fun i => has j (v i)) _ hit
      have live : C.computed i = true := by
        apply Bool.eq_true_of_ne_false
        intro raw
        apply new j hj (feed i)
        rw [show (fun w => X w (feed i)) = v i from
          funext fun w => (C.evaluate_input BitOp.eval (X w ∘ feed) i raw).symm]
        exact h
      have inside := blocks.1.mem_iff.mpr
        (List.mem_filter.mpr ⟨List.mem_finRange i,live⟩)
      obtain ⟨b,mem,inside⟩ := List.mem_flatMap.mp inside
      exact ⟨b,mem,i,inside,h,minimal⟩
    have each (b) (mem : b ∈ bs) : price*hits ids (owns b) ≤ b.2.length := by
      let js := ids.filter (fun j => decide (owns b j))
      have info (j) (hj : j ∈ js) := of_decide_eq_true (List.mem_filter.mp hj).2
      have le := localBound js (nd.filter _) (fun _ h => (List.mem_filter.mp h).1)
        (b.2.map v) (by rw [List.length_map]; exact (blocks.2.2 b mem).2.1) (by
          intro j hj
          obtain ⟨i,inside,h,before⟩ := info _ hj
          let earlier := b.2.filter fun p => decide (p.val < i.val)
          refine ⟨earlier.map v,List.Sublist.map v List.filter_sublist,?_,v i,h,?_⟩
          · intro f hf
            obtain ⟨p,hp,rfl⟩ := List.mem_map.mp hf
            exact before p (of_decide_eq_true (List.mem_filter.mp hp).2)
          intro x y same
          exact blocks.local_values mem x y i inside (fun p hp lt =>
            same _ (List.mem_map_of_mem (show p ∈ earlier from
              List.mem_filter.mpr ⟨hp,decide_eq_true lt⟩))))
      rw [List.length_map] at le
      rw [hits.count ids (fun j => decide (owns b j)) (by simp),List.countP_eq_length_filter]
      exact le
    have upper := hits.union ids bs owns (fun b => hits ids (owns b)) (fun _ _ => Nat.le_refl _)
    have count : hits ids (fun j => ∃ b ∈ bs, owns b j) = ids.length :=
      List.countP_eq_length.mpr (fun j h => by simp [covers j h])
    rw [count] at upper
    refine Nat.le_trans (Nat.mul_le_mul_left _ upper) (Nat.le_trans ?_ blocks.2.1)
    clear upper covers blocks count
    induction bs with
    | nil => simp
    | cons b bs ih =>
      rw [List.map_cons,List.map_cons,List.sum_cons,List.sum_cons,Nat.mul_add]
      exact Nat.add_le_add (each b (by simp)) (ih (fun a ha => each a (List.mem_cons_of_mem _ ha)))
  | @seq I M O X Z Y g G u U _ _ lhs rhs =>
    let known (j : J) := decide (∃ p, has j (fun w => Z w p))
    have a := lhs (ids.filter known) (nd.filter _)
      (fun _ h => of_decide_eq_true (List.mem_filter.mp h).2)
      (fun j h => new j (List.mem_filter.mp h).1)
      (fun js uniq sub => localBound js uniq (fun _ h => (List.mem_filter.mp (sub h)).1))
    have b := rhs (ids.filter (fun i => ¬ known i)) (nd.filter _)
      (fun j h => given j (List.mem_filter.mp h).1)
      (by
        intro j hj p h
        have hit : known j = true := decide_eq_true ⟨p,h⟩
        have miss := (List.mem_filter.mp hj).2
        simp [hit] at miss)
      (fun js uniq sub => localBound js uniq (fun _ h => (List.mem_filter.mp (sub h)).1))
    have len := List.length_eq_countP_add_countP known (l := ids)
    simp only [List.countP_eq_length_filter] at len
    rw [len,Nat.mul_add]
    exact Nat.add_le_add a b

/-- Suppose any subcollection of the requested outputs computed from
    at most k bits needs at least one bit per output in aggregate.
    Then any circuit partition with at most k imports per block needs
    at least as many total imports as requested outputs. Exclude outputs
    that can already be read directly from the original input. -/
theorem Low.imports (cheap : Low c k X Y g K)
    (ids : List J) (nd : ids.Nodup)
    (given : ∀ j ∈ ids, ∃ p, ∀ w, E w → Y w p = T w j)
    (new : ∀ j ∈ ids, ∀ p, ∃ w, E w ∧ X w p ≠ T w j)
    (localBound : ∀ js : List J, js.Nodup → js ⊆ ids →
      ∀ imports : List (W → Bool), imports.length ≤ k →
      (∀ x y, E x → E y → (∀ f ∈ imports, f x = f y) → ∀ j ∈ js, T x j = T y j) →
      js.length ≤ imports.length) :
    ids.length ≤ K := by
  rw [← Nat.one_mul ids.length]
  apply cheap.first_imports ids nd (fun j b => ∀ w, E w → b w = T w j) given
  · intro j hj p eq
    obtain ⟨w,hw,ne⟩ := new j hj p
    exact ne (eq _ hw)
  intro js uniq sub l le each
  rw [Nat.one_mul]
  apply localBound js uniq sub l le
  intro x y hx hy same j hj
  obtain ⟨_,part,_,_,eq,determined⟩ := each j hj
  rw [← eq x hx,← eq y hy]
  exact determined x y (fun _ h => same _ (part.subset h))

/-- A sufficient range test. If every j+1 requested coordinates attain
    more than 2^j different tuples on E for j ≤ k, no j incoming bits
    can determine that many outputs. -/
theorem Low.imports_of_range (cheap : Low c k X Y g K)
    (ids : List J) (nd : ids.Nodup)
    (given : ∀ j ∈ ids, ∃ p, ∀ w, E w → Y w p = T w j)
    (new : ∀ j ∈ ids, ∀ p, ∃ w, E w ∧ X w p ≠ T w j)
    (range : ∀ n ≤ k, ∀ js : List J, js.Nodup → js ⊆ ids → js.length = n+1 →
      ¬Accounting.possibilities E (fun w => js.map (T w)) (2^n)) :
    ids.length ≤ K := by
  apply cheap.imports ids nd given new
  intro js uniq sub imports width same
  apply Nat.le_of_not_gt
  intro lt
  let l := js.take (imports.length+1)
  have part : l ⊆ js := List.take_subset _ _
  apply range _ width l (uniq.sublist (List.take_sublist ..)) (fun _ h => sub (part h))
    (by simp [l,Nat.min_eq_left lt])
  let code (w : W) (i : Fin imports.length) := imports.get i w
  let decode (x : Bits imports.length) :=
    if h : ∃ w, E w ∧ code w = x then l.map (T h.choose) else []
  apply (Accounting.bits E code).map decode
  intro w hw
  have h : ∃ z, E z ∧ code z = code w := ⟨_,hw,rfl⟩
  unfold decode
  rw [dite_eq_left h]
  apply List.map_congr_left
  intro j hj
  apply same w h.choose hw h.choose_spec.1 _ _ (part hj)
  intro f mem
  obtain ⟨i,rfl⟩ := List.get_of_mem mem
  exact congrFun h.choose_spec.2.symm i

end Verity.Transfer
