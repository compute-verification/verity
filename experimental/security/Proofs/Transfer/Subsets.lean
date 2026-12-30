module

public import security.Proofs.Transfer.Sources
public import security.Proofs.Transfer.Bound

/-! One gate lower bound restricts the conditional complexity of
    every selection of actual wires on the same successful draws. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer
open Verity Program Classical
variable {R I J Y : Type} {rs : List R} {X : R → I → Bool}
    {L g k α den : Nat} {C : CircuitDescription BitOp}
    {feed : C.Gate → I} {pin : J → C.Gate} {E : R → Prop}

private theorem raw (i : C.Gate) (hi : C.computed i = false) :
    ∃ p, ∀ r, E r → X r p = trace C feed X r i :=
  ⟨feed i,fun r _ => (C.evaluate_input BitOp.eval (X r ∘ feed) i hi).symm⟩

/-- One set of at least L computed gates works simultaneously for
    every selection. Use the first representative of each function of
    the challenge absent from X. By Complexity.missing_lower, any
    selection reproducible with g gates and k extra bits contains at
    most g+k of those representatives. -/
theorem shared_transfer {check : R → (J → Bool) → Prop}
    (hard : Task.Hard rs (fun y => ∃ g < L, X ⟶[BitOp.eval,fun _ => True,g] y)
      check α den)
    (often : α * rs.length < den * hits rs E)
    (passed : ∀ r, E r → check r (trace C feed X r ∘ pin)) :
    L ≤ (Complexity.missing C E X (trace C feed X)).length := by
  let τ := trace C feed X
  let m := (Complexity.missing C E X τ).length
  have replay : X ⟶[BitOp.eval,E,m] τ :=
    (Complexity.trace_iff C E X τ feed BitOp.eval
      (fun _ _ => C.evaluate_correct _ _) raw).mpr (Nat.le_refl _)
  obtain ⟨B,cost,f,p,agree⟩ := replay
  apply Nat.le_trans _ cost
  apply Nat.le_of_not_gt
  intro lt
  let y r := trace B f X r ∘ p ∘ pin
  have bound := hard y ⟨_,lt,B,Nat.le_refl _,f,p ∘ pin,fun _ _ => rfl⟩
  refine Nat.not_le_of_gt often (Nat.le_trans (Nat.mul_le_mul_left _ (hits.mono rs ?_)) bound)
  intro r hr
  change check r ((B.evaluate BitOp.eval (X r ∘ f) ∘ p) ∘ pin)
  rw [agree r hr]
  exact passed r hr

/-- If a report must cost L gates and passes on E, every fixed set of
    D distinct computed wires costs at least D − (G − L) in gates plus
    extra bits, over E. The selection can include arbitrary internal
    wires and is subject to no topological restriction. -/
theorem subset_transfer {check : R → (J → Bool) → Prop}
    (hard : Task.Hard rs (fun y => ∃ g < L, X ⟶[BitOp.eval,fun _ => True,g] y)
      check α den)
    (often : α * rs.length < den * hits rs E)
    (passed : ∀ r, E r → check r (trace C feed X r ∘ pin))
    (read : Y → C.Gate)
    (small : X ⟶[BitOp.eval,E,g,k] (fun r => trace C feed X r ∘ read)) :
    L + (used C read).length ≤ C.computedGates.length + (g+k) := by
  let m := Complexity.missing C E X (trace C feed X)
  let selected := fun i => decide (∃ j, read j = i)
  let other := fun i => decide (¬selected i = true)
  have lower : L ≤ m.length := shared_transfer hard often passed
  have upper : m.countP selected ≤ g+k := by
    rw [List.countP_eq_length_filter]
    exact Complexity.missing_lower C E X (trace C feed X) BitOp.eval read small
  have left : m.countP other ≤ C.computedGates.countP other := by
    rw [List.countP_eq_length_filter,List.countP_eq_length_filter]
    exact (List.Sublist.filter _ (Complexity.missing_sublist C E X
      (trace C feed X) raw)).length_le
  have split (l : List C.Gate) : l.length = l.countP selected + l.countP other :=
    List.length_eq_countP_add_countP selected
  have a := split m
  have b := split C.computedGates
  change L + (C.computedGates.filter selected).length ≤ _
  rw [← List.countP_eq_length_filter]
  omega

/-- The G−L allowance is shared. Add even the positive savings of
    disjoint groups, with separate reproductions, on the same E. -/
theorem disjoint_subsets {check : R → (J → Bool) → Prop}
    (hard : Task.Hard rs (fun y => ∃ g < L, X ⟶[BitOp.eval,fun _ => True,g] y)
      check α den)
    (often : α * rs.length < den * hits rs E)
    (passed : ∀ r, E r → check r (trace C feed X r ∘ pin))
    (parts : List (List C.Gate)) (once : parts.flatten.Nodup)
    (paid : parts.flatten ⊆ C.computedGates)
    (g k : List C.Gate → Nat)
    (small : ∀ S ∈ parts, X ⟶[BitOp.eval,E,g S,k S] (fun r => trace C feed X r ∘ S.get)) :
    L + (parts.map (fun S => S.length - (g S + k S))).sum ≤ C.computedGates.length := by
  let m := Complexity.missing C E X (trace C feed X)
  have lower : L ≤ m.length := shared_transfer hard often passed
  let extra := fun i => decide (i ∉ m)
  have inside : m ⊆ C.computedGates :=
    (Complexity.missing_sublist C E X (trace C feed X) raw).subset
  have nd : m.Nodup := (List.nodup_finRange _).filter _
  have upper : m.length + parts.flatten.countP extra ≤ C.computedGates.length := by
    rw [List.countP_eq_length_filter,← List.length_append]
    have unique : (m ++ parts.flatten.filter extra).Nodup := by
      refine List.nodup_append.mpr ⟨nd,once.filter _,?_⟩
      intro i hi j hj eq
      exact (of_decide_eq_true (List.mem_filter.mp hj).2) (eq ▸ hi)
    apply unique.length_le_of_subset
    intro i hi
    rcases List.mem_append.mp hi with h|h
    · exact inside h
    · exact paid (List.mem_filter.mp h).1
  apply Nat.le_trans _ upper
  apply Nat.add_le_add lower
  clear upper paid
  induction parts with
  | nil => simp
  | cons S tail ih =>
    rw [List.flatten_cons] at once ⊢
    rw [List.map_cons,List.sum_cons,List.countP_append]
    apply Nat.add_le_add _ (ih (List.nodup_append.mp once).2.1 (fun t h =>
      small t (List.mem_cons_of_mem _ h)))
    let hit := fun i => decide (i ∈ m)
    have split : S.length = S.countP hit + S.countP extra := by
      simpa [hit,extra] using List.length_eq_countP_add_countP (l := S) hit
    have bound : S.countP hit ≤ g S + k S := by
      rw [List.countP_eq_length_filter]
      apply Nat.le_trans _ (Complexity.missing_lower C E X (trace C feed X) BitOp.eval
        S.get (small S (List.mem_cons_self ..)))
      apply List.Nodup.length_le_of_subset ((List.nodup_append.mp once).1.filter hit)
      intro i hi
      obtain ⟨hs,hm⟩ := List.mem_filter.mp hi
      refine List.mem_filter.mpr ⟨of_decide_eq_true hm,?_⟩
      exact @decide_eq_true _ (Classical.propDecidable _) (List.get_of_mem hs)
    omega

end Verity.Transfer
