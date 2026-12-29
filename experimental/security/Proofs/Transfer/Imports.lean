import security.Proofs.Communication
import security.Proofs.Transfer.Finite

/-! Lower bounds on communication from the outputs visible in one block.
    The inputs to a block may themselves be arbitrary functions of the
    entire draw. Their values determine every gate in the block. -/
set_option autoImplicit false
namespace Verity.Transfer
open Verity Program Classical

variable {W I O J : Type} {X : W → I → Bool} {Y : W → O → Bool}
  {c k g K : Nat} {T : W → J → Bool} {E : W → Prop}

/-- A block's incoming wires determine its outputs, even when two blocks
    import wires from one another at different points in the circuit. -/
theorem Blocks.local_values {C : CircuitDescription BitOp} {feed : C.Gate → I}
    {bs : List (Block C)} (blocks : Blocks C bs c k K X feed)
    {b : Block C} (mem : b ∈ bs) (x y : W)
    (same : ∀ p ∈ b.2, C.evaluate BitOp.eval (X x ∘ feed) p = C.evaluate BitOp.eval (X y ∘ feed) p) :
    ∀ i ∈ b.1, C.evaluate BitOp.eval (X x ∘ feed) i = C.evaluate BitOp.eval (X y ∘ feed) i := by
  intro i inside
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
      · exact ih _ (args p).isLt old
      · exact same a arg
      exact (C.evaluate_input BitOp.eval (X x ∘ feed) a base.1).trans
        ((base.2 x y).trans (C.evaluate_input BitOp.eval (X y ∘ feed) a base.1).symm)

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
  induction cheap generalizing ids with
  | @circuit I O X Y g K C bs size feed blocks read ok =>
    let v (p : C.Gate) w := C.evaluate BitOp.eval (X w ∘ feed) p
    let owns (b : Block C) (j : J) := ∃ i ∈ b.1, ∀ w, E w → v i w = T w j
    have covers (j) (hj : j ∈ ids) : ∃ b ∈ bs, owns b j := by
      obtain ⟨p,eq⟩ := given _ hj
      have hit (w) (h : E w) : v (read p) w = T w j := by
        rw [← eq w h,← ok w]
        rfl
      have live : C.computed (read p) = true := by
        cases e : C.computed (read p) with
        | true => rfl
        | false =>
          obtain ⟨w,hw,ne⟩ := new j hj (feed (read p))
          exact False.elim (ne ((C.evaluate_input _ _ _ e).symm.trans (hit w hw)))
      have inside := blocks.1.mem_iff.mpr
        (List.mem_filter.mpr ⟨List.mem_finRange (read p),live⟩)
      obtain ⟨b,mem,has⟩ := List.mem_flatMap.mp inside
      exact ⟨b,mem,_,has,hit⟩
    have each (b) (mem : b ∈ bs) : hits ids (owns b) ≤ b.2.length := by
      let js := ids.filter (fun j => decide (owns b j))
      have info (j) (hj : j ∈ js) := of_decide_eq_true (List.mem_filter.mp hj).2
      have le := localBound js (nd.filter _) (fun _ h => (List.mem_filter.mp h).1)
        (b.2.map v) (by rw [List.length_map]; exact (blocks.2.2 b mem).2.1) (by
          intro x y hx hy same j hj
          obtain ⟨i,inside,eq⟩ := info _ hj
          rw [← eq _ hx,← eq _ hy]
          exact blocks.local_values mem x y (fun _ hp => same _ (List.mem_map_of_mem hp))
            i inside)
      rw [List.length_map] at le
      rw [hits.count ids (fun j => decide (owns b j)) (by simp),List.countP_eq_length_filter]
      exact le
    have upper := hits.union ids bs owns (fun b => b.2.length) each
    have count : hits ids (fun j => ∃ b ∈ bs, owns b j) = ids.length :=
      List.countP_eq_length.mpr (fun j h => by simp [covers j h])
    rw [count] at upper
    exact Nat.le_trans upper blocks.2.1
  | @seq I M O X Z Y g G u U _ _ first last =>
    let known (j : J) := decide (∃ p, ∀ w, E w → Z w p = T w j)
    have a := first (ids.filter known) (nd.filter _)
      (fun _ h => of_decide_eq_true (List.mem_filter.mp h).2)
      (fun j h => new j (List.mem_filter.mp h).1)
      (fun js uniq sub => localBound js uniq (fun _ h => (List.mem_filter.mp (sub h)).1))
    have b := last (ids.filter (fun i => ¬ known i)) (nd.filter _)
      (fun j h => given j (List.mem_filter.mp h).1)
      (by
        intro j hj p
        apply byContradiction
        intro no
        have hit : known j = true := decide_eq_true
          ⟨p,fun w hw => byContradiction fun ne => no ⟨w,hw,ne⟩⟩
        have miss := (List.mem_filter.mp hj).2
        simp [hit] at miss)
      (fun js uniq sub => localBound js uniq (fun _ h => (List.mem_filter.mp (sub h)).1))
    have len := List.length_eq_countP_add_countP known (l := ids)
    simp only [List.countP_eq_length_filter] at len
    omega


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
