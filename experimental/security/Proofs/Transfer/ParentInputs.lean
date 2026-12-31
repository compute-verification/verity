module

public import security.Proofs.Transfer.AllInputs

/-! Count input wires consumed outside the reported outputs. A primary
    wire constant on the probes can feed an allocated parent only if
    another gate outside the allocation accounts for that use. -/

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false
set_option autoImplicit false
namespace Verity.Transfer.Parents.Allocation
open Verity Program Classical
variable {W I J : Type} {X : W → I → Bool} {T : W → J → Bool} {E : W → Prop}
  {C : CircuitDescription BitOp} {feed : C.Gate → I} {pin : J → C.Gate}
  {pulse : J → W → Prop} {s : Nat}

private def Stable (E : W → Prop) (τ : W → C.Trace) (p : C.Gate) :=
  ∀ w z, E w → E z → τ w p = τ z p

local notation "val" => trace C feed X
local notation "steady" => Stable (C := C) E val

private theorem short (p : C.Gate) (live : ¬steady p) :
    ((C.sources p).filter fun u => decide (steady u)).length ≤ 1 := by
  cases e : C.gate p with
  | input => simp [CircuitDescription.sources,e]
  | apply op args =>
    cases op
    let q (j : Fin 2) : C.Gate := (args j).castLE (Nat.le_of_lt p.isLt)
    have src : C.sources p = [q 0,q 1] := by
      rw [CircuitDescription.sources,e]
      exact List.ofFn_succ
    rw [src]
    have eq w : val w p = !(val w (q 0) && val w (q 1)) := by
      have h := C.evaluate_correct BitOp.eval (X w ∘ feed) p
      simp only [CircuitDescription.correctAt,e,BitOp.eval] at h
      exact h
    by_cases h : steady (q 0)
    · have no : ¬steady (q 1) := fun j => live (fun w z hw hz => by
        rw [eq,eq,h w z hw hz,j w z hw hz])
      simp [h,no]
    by_cases j : steady (q 1) <;> simp [h,j]

variable (a : Allocation X T E C feed pin pulse)
  (tests : Probes X T E pulse)
  (ok : ∀ w, E w → trace C feed X w ∘ pin = T w)

private def Pays (b p : C.Gate) :=
  steady p ∧ ∃ i, p ∈ C.sources (a.parent i) ∧ (∀ q ∈ C.sources (a.parent i), q = p ∨ q = b) ∧
      (∀ w, E w → val w (a.parent i) = !val w b)

private theorem unique_slot {b p q : C.Gate} (hp : a.Pays b p) (hq : a.Pays b q)
    (moving : ¬steady b) : p = q := by
  obtain ⟨sp,i,mem,_,compi⟩ := hp
  obtain ⟨_,j,_,all,compj⟩ := hq
  have same : i = j := (a.own j).2.2 i (fun w hw lo =>
    (a.own i).1 w hw ((compi w hw).trans ((compj w hw).symm.trans lo)))
  subst i
  exact (all p mem).resolve_right (fun e => moving (e ▸ sp))

include tests ok in
private theorem payer (i : J) (p : C.Gate) (edge : p ∈ C.sources (a.parent i))
    (stable : steady p) :
    ∃ b, a.Spare b ∧ ¬steady b ∧ a.Pays b p := by
  obtain ⟨w,hw,_,lo⟩ := (a.own i).2.1
  obtain ⟨z,hz,off,_⟩ := tests.toTests.off i i
  have zero := (a.up hz off).1
  have pair : ∃ b, b ∈ C.sources (a.parent i) ∧
      (∀ q ∈ C.sources (a.parent i), q = p ∨ q = b) ∧
      ∀ y, val y (a.parent i) = !(val y p && val y b) := by
    cases e : C.gate (a.parent i) with
    | input => simp [CircuitDescription.sources,e] at edge
    | apply op args =>
      cases op
      let f (j : Fin 2) : C.Gate := (args j).castLE (Nat.le_of_lt (a.parent i).isLt)
      have src : C.sources (a.parent i) = [f 0,f 1] := by
        rw [CircuitDescription.sources,e]
        exact List.ofFn_succ
      have eq y : val y (a.parent i) = !(val y (f 0) && val y (f 1)) := by
        have h := C.evaluate_correct BitOp.eval (X y ∘ feed) (a.parent i)
        simp only [CircuitDescription.correctAt,e,BitOp.eval] at h
        exact h
      rw [src] at edge ⊢
      rcases (show p = f 0 ∨ p = f 1 from by simpa using edge) with rfl|rfl
      · exact ⟨f 1,by simp,by simp,eq⟩
      · exact ⟨f 0,by simp,by simp [or_comm],fun y => (eq y).trans (by rw [Bool.and_comm])⟩
  obtain ⟨b,hb,only,gate⟩ := pair
  have one : val w p = true ∧ val w b = true := by simpa [gate] using lo
  have comp y (hy : E y) : val y (a.parent i) = !val y b := by
    rw [gate,stable y w hy hw,one.1,Bool.true_and]
  have moving : ¬steady b := fun same => by
    rw [comp z hz,same z w hz hw,one.2] at zero
    contradiction
  refine ⟨b,⟨?_,?_,?_⟩,moving,stable,i,edge,only,comp⟩
  · apply Bool.eq_true_of_ne_false
    intro raw
    have read y : val y b = X y (feed b) := C.evaluate_input _ _ _ raw
    obtain ⟨y,hy,low,_,high⟩ := tests.high i i (feed b) ⟨w,hw,(read w).symm.trans one.2⟩
    have := (a.up hy low).1
    rw [comp y hy,read y,high] at this
    contradiction
  · exact fun j eq => a.no_feedback ok i j (eq ▸ hb)
  intro j eq
  obtain ⟨y,hy,h₁,h₂⟩ := tests.toTests.off i j
  have := (a.up hy h₁).1
  rw [comp y hy,eq,(a.up hy h₂).1] at this
  contradiction

include a tests ok in
/-- At most 2s distinct stable wires can directly enter non-output
    gates. Each spare has two slots. When a parent reads a stable wire,
    its other input is a unique moving spare, leaving one of its slots
    available to count that wire. Stability is tested only on E. -/
theorem stable_inputs (js : List J) (nd : js.Nodup)
    (cap : C.computedGates.length ≤ 2*js.length+s) :
    ∃ ports : List C.Gate, ports.length ≤ 2*s ∧
      ∀ i ∈ C.computedGates, (∀ j, i ≠ pin j) → ∀ p ∈ C.sources i,
        (∀ w z, E w → E z → val w p = val z p) → p ∈ ports := by
  let extras := C.computedGates.filter fun p => decide (a.Spare p)
  let here (b) := (C.sources b).filter fun u => decide (steady u)
  let need (b) := ∃ p, ¬steady b ∧ a.Pays b p
  let slots (b) := if h : need b then h.choose :: here b else here b
  have each (b) : (slots b).length ≤ 2 := by
    unfold slots
    split
    · rename_i h
      exact Nat.succ_le_succ (short b h.choose_spec.1)
    · have h := source_count (C := C) [b]
      simp at h
      exact Nat.le_trans (List.length_filter_le _ _) h
  have total (l) : (List.flatMap slots l).length ≤ 2*l.length := by
    induction l with
    | nil => simp
    | cons b l ih =>
      rw [List.flatMap_cons,List.length_append,List.length_cons,Nat.mul_add]
      have := each b
      omega
  have take b (h : a.Spare b) : b ∈ extras :=
    List.mem_filter.mpr ⟨List.mem_filter.mpr ⟨List.mem_finRange _,h.1⟩,decide_eq_true h⟩
  refine ⟨extras.flatMap slots, Nat.le_trans (total extras)
    (Nat.mul_le_mul_left 2 (a.extra_count js nd cap)),?_⟩
  intro i hi outside p edge stable
  by_cases parent : ∃ j, i = a.parent j
  · obtain ⟨j,rfl⟩ := parent
    obtain ⟨b,hb,move,pay⟩ := a.payer tests ok j p edge stable
    have wants : need b := ⟨p,move,pay⟩
    refine List.mem_flatMap.mpr ⟨b,take b hb,?_⟩
    rw [show slots b = wants.choose :: here b from dite_eq_left wants]
    exact List.mem_cons.mpr (.inl (a.unique_slot pay wants.choose_spec.2 move))
  have sp : a.Spare i := ⟨(List.mem_filter.mp hi).2,outside,fun j e => parent ⟨j,e⟩⟩
  have local' : p ∈ here i := List.mem_filter.mpr ⟨edge,decide_eq_true stable⟩
  refine List.mem_flatMap.mpr ⟨i,take i sp,?_⟩
  unfold slots
  split
  · exact List.mem_cons_of_mem _ local'
  · exact local'

end Verity.Transfer.Parents.Allocation
