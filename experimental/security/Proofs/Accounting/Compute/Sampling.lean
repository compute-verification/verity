module

public import verity.protocols.accounting.compute.Compute
public import security.Definitions.Protocols.SPOT
public import security.Proofs.Protocols.Sampling

/-! Coverage of the sampling design for a minimum number of surviving positions. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Compute
open Security
variable {Block Pos R : Type}

-- In a sorted list the first k entries cost at most any k or more entries.
private theorem cheapest (cost : Pos → Nat) (p : Pos → Bool) (l : List Pos)
    (sorted : l.Pairwise (fun a b => cost a ≤ cost b)) (k : Nat) (h : k ≤ (l.filter p).length) :
    ((l.take k).map cost).sum ≤ ((l.filter p).map cost).sum := by
  induction l generalizing k with
  | nil => simp
  | cons a l ih =>
    obtain ⟨least,tail⟩ := List.pairwise_cons.mp sorted
    cases k with
    | zero => simp
    | succ k =>
      rw [List.filter_cons] at h ⊢
      split at h
      · next yes =>
        rw [ite_eq_left yes]
        simpa using Nat.add_le_add_left (ih tail k (by simpa using h)) (cost a)
      · next no =>
        rw [ite_eq_right no]
        have lt : k < l.length := Nat.lt_of_lt_of_le h (List.length_filter_le _ _)
        refine Nat.le_trans ?_ (ih tail (k+1) h)
        rw [List.take_succ_eq_append_getElem lt]
        have lower := least l[k] (List.getElem_mem lt)
        simp only [List.map_append,List.sum_append,List.take_succ_cons,List.map_cons,
          List.sum_cons,List.map_nil,List.sum_nil]
        omega

theorem sortedCounts_eq (xs : List Nat) : sortedCounts xs = xs.mergeSort := by
  unfold sortedCounts
  split
  · next same =>
    apply Eq.symm
    apply List.mergeSort_of_pairwise
    apply List.pairwise_of_forall_mem_list
    intro a ha b hb
    have eq := List.all_eq_true.mp same
    simp [eq_of_beq (eq a ha),eq_of_beq (eq b hb)]
  · rfl

private theorem cheapest_filter (cost : Pos → Nat) (p : Pos → Bool) (l : List Pos)
    (k : Nat) (h : k ≤ (l.filter p).length) :
    (((l.map cost).mergeSort).take k).sum ≤ ((l.filter p).map cost).sum := by
  let le := fun a b => decide (cost a ≤ cost b)
  have sorted := List.pairwise_mergeSort (le := le)
    (by simp [le]; intros; omega) (by simp [le]; intros; omega) l
  simp only [le,decide_eq_true_eq] at sorted
  have perm := (List.mergeSort_perm l le).filter p
  have result := cheapest cost p (l.mergeSort le) sorted k (by rw [perm.length_eq]; exact h)
  rw [List.map_take,List.map_mergeSort (s := fun a b => decide (a ≤ b))
      (fun _ _ _ _ => rfl),(perm.map cost).sum_nat] at result
  exact result

theorem coverage_of_check [DecidableEq Pos] (s : SPOT.Table Pos R Block) (t : Threshold)
    (check : checkCoverage s t = true) :
    Coverage s.design s.first s.second (fun M => ((Batch.ofTable s).survivors M).length < t.minSurvivors) t.error := by
  simp only [checkCoverage,Bool.and_eq_true_iff] at check
  obtain ⟨⟨⟨valid,_⟩,_⟩,rest⟩ := check
  obtain ⟨pos,_,_,bound⟩ := of_decide_eq_true rest
  refine Coverage.of_counts s _ _ valid pos ?_
  intro M lost
  let keep := fun i => (s.stageOne i).all fun b => !M b
  change (s.first.filter keep).length < t.minSurvivors at lost
  have total := (List.filter_append_perm keep s.first).length_eq
  rw [List.length_append] at total
  have enough := cheapest_filter s.minDetections (fun a => !keep a) s.first
    (s.first.length + 1 - t.minSurvivors) (by omega)
  refine Nat.le_trans ?_ bound
  dsimp only [maxUndetected]
  rw [sortedCounts_eq]
  exact Nat.sub_le_sub_left enough _

/-- For a fixed public threshold, all group assignments have coverage.
    This counts positions. Identifying them with distinct units of work
    and justifying their prerequisites belong to the accounting claim. -/
theorem Batch.grouped_coverage (b : Batch Pos Block) (groups : Nat) (children : Block → Nat)
    (group : (j : Block) → Fin (children j) → Fin groups) (t : Threshold)
    (ok : checkGroupedCoverage b.positions.length groups t = true) :
    Coverage (b.grouped groups children group).design b.positions (List.range groups)
      (fun M => (b.survivors M).length < t.minSurvivors) t.error := by
  obtain ⟨valid,limits⟩ := Bool.and_eq_true_iff.mp ok
  obtain ⟨positive,_,_,bound⟩ := of_decide_eq_true limits
  refine Coverage.of_lower_bound (b.grouped groups children group) _ _ valid (by simpa [grouped] using positive)
    (fun _ => 1) ?_ ?_
  · intro a j _ k
    apply List.countP_pos_iff.mpr
    exact ⟨(group j k).val, List.mem_range.mpr (group j k).isLt, by
      apply List.contains_iff_mem.mpr
      exact List.mem_filter.mpr ⟨List.mem_finRange _, by simp⟩⟩
  · intro M lost
    let keep := fun i => (b.needs i).all fun j => !M j
    change (b.positions.filter keep).length < t.minSurvivors at lost
    have total := (List.filter_append_perm keep b.positions).length_eq
    rw [List.length_append] at total
    have ones (xs : List Pos) : (xs.map fun _ => 1).sum = xs.length := by
      induction xs with
      | nil => rfl
      | cons _ _ ih => simp [ih,Nat.add_comm]
    simp only [grouped,List.length_range,ones]
    exact Nat.le_trans (Nat.sub_le_sub_left (show b.positions.length + 1 - t.minSurvivors ≤
      (b.positions.filter fun i => !keep i).length by omega) _) bound

open Rounds in
/-- The design in a successfully built compute check has coverage.
    Soundness still requires SPOT to check the selected children. -/
theorem coverage_of_build {I : Inputs} [DecidableEq Pos]
    (v : Party) (buildCheck : List Pos → Protocol (Local I) (Fin 1) Unit)
    (recognise : Rounds.Message → SPOT.Table Pos R Block → Bool)
    (s : SPOT.Table Pos R Block) (t : Threshold) (p : Protocol (Local I) (Fin 1) Unit)
    (ok : computeAccounting v buildCheck recognise s t = .ok p) :
    Coverage s.design s.first s.second (fun M => ((Batch.ofTable s).survivors M).length < t.minSurvivors) t.error := by
  apply coverage_of_check
  cases h : checkCoverage s t
  · unfold computeAccounting at ok
    rw [h] at ok
    cases ok
  · rfl

open Rounds in
/-- The proof returned with a compute check uses precisely the design
    certified for this threshold. The schedule fits every sample, including
    repeated children, and the widths cover exactly the two tables. -/
theorem coverage_with_spot {I : Inputs} {p v : Party} {X : Type} [DecidableEq Pos]
    {s : SPOT.Table Pos R Block} {t : Threshold}
    {buildCheck : List Pos → Protocol (Local I) (Fin 1) Unit} {recognise : Rounds.Message → SPOT.Table Pos R Block → Bool}
    {witness : I p X} {first second : I v Rounds.Message × Nat}
    {width capacity : Nat} {commit : X → Pos → List Block → Option Rounds.Message}
    {encode : Rounds.Message → Rounds.Message → Pos → Block → Nat → Option Rounds.Message}
    {argument : Fin capacity → Protocol (Send I p v) (Fin 1) (Fin 1)}
    {proof : Protocol (Send I p v) (Fin 1) Unit} {work : Protocol (Local I) (Fin 1) Unit}
    (built : computeWithSpot s t buildCheck recognise witness first second width commit encode capacity argument =
      .ok (proof,work)) :
    proof = spot witness first second width commit (fun _ => some s.sampler)
      (SPOT.Table.lookup s.first) (SPOT.Table.lookup s.second) encode capacity argument ∧
    s.first.length = 2^first.2 ∧ s.second.length = 2^second.2 ∧ s.fits capacity ∧
    Coverage s.design s.first s.second (fun M => ((Batch.ofTable s).survivors M).length < t.minSurvivors) t.error := by
  by_cases sizes : (s.first.length == 2^first.2 && s.second.length == 2^second.2) = true
  · obtain ⟨one,two⟩ := Bool.and_eq_true_iff.mp sizes
    by_cases fit : s.fits capacity
    · cases account : computeAccounting v buildCheck recognise s t with
      | error err => simp [computeWithSpot,sizes,fit,account] at built; contradiction
      | ok graph =>
        simp [computeWithSpot,sizes,fit,account] at built
        cases built
        exact ⟨rfl,eq_of_beq one,eq_of_beq two,fit,coverage_of_build _ _ _ _ _ _ account⟩
    · simp [computeWithSpot,sizes,fit] at built; contradiction
  · simp [computeWithSpot,sizes] at built
    contradiction

end Verity.Compute
