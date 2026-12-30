module

public import security.Properties.Compute
public import security.Proofs.Protocols.Sampling
public import security.Proofs.Accounting.Compute.Conditional
public import security.Proofs.Complexity.Trace

/-! A design supplies SPOT's sample pairs. The family E used to price
    surviving positions is separate and must be justified for each claim. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Compute
open Security PoUW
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

theorem sufficient_sound [DecidableEq Pos] (s : SPOT.Table Pos R Block) (t : Target) : Sufficient s t := by
  intro check
  simp only [sufficient,Bool.and_eq_true_iff] at check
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
  dsimp only [maxPositive]
  rw [sortedCounts_eq]
  exact Nat.sub_le_sub_left enough _

/-- For a fixed public target, all group assignments have coverage.
    This counts positions. Identifying them with distinct units of work
    and justifying their prerequisites belong to the accounting claim. -/
theorem Batch.grouped_coverage (b : Batch Pos Block) (groups : Nat) (children : Block → Nat)
    (group : (j : Block) → Fin (children j) → Fin groups) (t : Target)
    (ok : groupedSufficient b.positions.length groups t = true) :
    Coverage (b.grouped groups children group).design b.positions (List.range groups)
      (b.harmful t) t.error := by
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
    (v : Party) (pouw : List Pos → Protocol (Local I) (Fin 1) Unit)
    (recognise : Rounds.Message → SPOT.Table Pos R Block → Bool)
    (s : SPOT.Table Pos R Block) (t : Target) (p : Protocol (Local I) (Fin 1) Unit)
    (ok : computeAccounting v pouw recognise s t = .ok p) :
    Coverage s.design s.first s.second ((nominations s).harmful t) t.error := by
  apply sufficient_sound
  cases h : sufficient s t
  · unfold computeAccounting at ok
    rw [h] at ok
    cases ok
  · rfl

open Rounds in
/-- The proof returned with a compute check uses precisely the design
    certified for this target. The schedule fits every sample, including
    repeated children, and the widths cover exactly the two tables. -/
theorem coverage_with_spot {I : Inputs} {p v : Party} {X : Type} [DecidableEq Pos]
    {s : SPOT.Table Pos R Block} {t : Target}
    {pouw : List Pos → Protocol (Local I) (Fin 1) Unit} {recognise : Rounds.Message → SPOT.Table Pos R Block → Bool}
    {witness : I p X} {first second : I v Rounds.Message × Nat}
    {width capacity : Nat} {commit : X → Pos → List Block → Option Rounds.Message}
    {encode : Rounds.Message → Rounds.Message → Pos → Block → Nat → Option Rounds.Message}
    {argument : Fin capacity → Protocol (Send I p v) (Fin 1) (Fin 1)}
    {proof : Protocol (Send I p v) (Fin 1) Unit} {work : Protocol (Local I) (Fin 1) Unit}
    (built : computeWithSpot s t pouw recognise witness first second width commit encode capacity argument =
      .ok (proof,work)) :
    proof = spot witness first second width commit (fun _ => some s.sampler)
      (SPOT.Table.lookup s.first) (SPOT.Table.lookup s.second) encode capacity argument ∧
    s.first.length = 2^first.2 ∧ s.second.length = 2^second.2 ∧ s.fits capacity ∧
    Coverage s.design s.first s.second ((nominations s).harmful t) t.error := by
  by_cases sizes : (s.first.length == 2^first.2 && s.second.length == 2^second.2) = true
  · obtain ⟨one,two⟩ := Bool.and_eq_true_iff.mp sizes
    by_cases fit : s.fits capacity
    · cases account : computeAccounting v pouw recognise s t with
      | error err => simp [computeWithSpot,sizes,fit,account] at built; contradiction
      | ok graph =>
        simp [computeWithSpot,sizes,fit,account] at built
        cases built
        exact ⟨rfl,eq_of_beq one,eq_of_beq two,fit,coverage_of_build _ _ _ _ _ _ account⟩
    · simp [computeWithSpot,sizes,fit] at built; contradiction
  · simp [computeWithSpot,sizes] at built
    contradiction

variable {Op : Nat → Type}

/-- Supply only the surviving positions, even if the full tuple and the
    declared tuple disagree everywhere else. Each excluded bit adds at
    most one gate to the cost of recovering the whole trace. -/
theorem restrict_positions {W : Type} {c : Nat}
    (C : CircuitDescription Op) (eval : ∀ {n}, Op n → Bits n → Bool)
    (E : W → Prop) (τ : W → C.Trace) (z declared : W → Pos → Bool)
    (positions : List Pos) (keep : Pos → Bool)
    (valid : ∀ a, E a → ∀ g, C.correctAt eval (τ a) g)
    (full : (given C τ z positions) ⟶[eval,E,c] τ)
    (agree : ∀ i ∈ positions.filter keep, ∀ a, E a → declared a i = z a i) :
    (given C τ declared (positions.filter keep)) ⟶[eval,E,c + (positions.length - (positions.filter keep).length)] τ := by
  let lost := (positions.attach.filter fun i => ¬keep i.val).map (Sum.inr (α := C.Gate))
  have size : lost.length = positions.length - (positions.filter keep).length := by
    have total := List.length_eq_countP_add_countP keep (l := positions)
    unfold lost
    rw [List.length_map, ← List.countP_eq_length_filter, ← List.countP_eq_length_filter,
        List.countP_attach (p := fun i => ¬keep i)]
    omega
  rw [← size]
  refine Complexity.drop_wires C E _ τ Sum.inl eval valid ?_ full lost ?_
  · exact fun g h => ⟨.inl g,fun w _ => by simp [given,inputs,h]⟩
  rintro (g|i) outside
  · exact ⟨.inl g,fun _ _ => rfl⟩
  have kept : i.val ∈ positions.filter keep := by
    apply List.mem_filter.mpr
    refine ⟨i.property,Classical.byContradiction fun h => outside ?_⟩
    exact List.mem_map_of_mem (List.mem_filter.mpr ⟨List.mem_attach _ i,decide_eq_true h⟩)
  exact ⟨.inr ⟨i.val,kept⟩,agree _ kept⟩

/-- Count failures on the original sample space including aborts. -/
private theorem combine {Seed : Type} (pairs : List Seed) (t : Target)
    {one spotError workError goal : Seed → Prop} {enough : Prop}
    (spot : enough ∨ hits pairs one ≤ t.error.allowance pairs.length + hits pairs spotError)
    (work : enough → ∀ w, one w → ¬workError w → goal w) :
    hits pairs (fun w => one w ∧ ¬goal w) ≤
      t.error.allowance pairs.length + hits pairs spotError + hits pairs workError := by
  rcases spot with ok | rare
  · refine Nat.le_trans (hits.mono pairs ?_) (Nat.le_add_left _ _)
    intro w h
    exact Classical.byContradiction fun clean => h.2 (work ok w h.1 clean)
  · exact Nat.le_trans (hits.mono pairs (fun _ h => h.1)) (Nat.le_trans rare (Nat.le_add_right _ _))

/-- PoUW links the surviving declared bits to the corresponding bits
    of z throughout E. A separate argument prices the full tuple z jointly.
    SPOT bounds what can be lost when only the surviving bits are supplied.
    C can depend on the sample pair but is fixed across E for each pair. -/
theorem accounting {W Seed : Type} {c : Nat} (pairs : List Seed) (b : Batch Pos Block) (t : Target) (M : Block → Bool)
    (one spotError workError : Seed → Prop)
    (spot : ¬b.harmful t M ∨
      hits pairs one ≤ t.error.allowance pairs.length + hits pairs spotError)
    (C : Seed → CircuitDescription Op)
    (eval : ∀ {n}, Op n → Bits n → Bool) (E : W → Prop)
    (τ : ∀ w, W → (C w).Trace) (z declared : Seed → W → Pos → Bool)
    (valid : ∀ w a, E a → ∀ g, (C w).correctAt eval (τ w a) g)
    (full : ∀ w, one w → ¬workError w →
      (given (C w) (τ w) (z w) b.positions) ⟶[eval,E,c] (τ w))
    (pouw : ∀ w, one w → ¬workError w →
      ∀ i ∈ credited b.positions b.needs M, ∀ a, E a → declared w a i = z w a i) :
    hits pairs (fun w => one w ∧
      ¬((given (C w) (τ w) (declared w) (credited b.positions b.needs M))
        ⟶[eval,E,c + (b.positions.length - t.minSurvivors)] (τ w))) ≤
      t.error.allowance pairs.length + hits pairs spotError + hits pairs workError := by
  apply combine pairs t spot
  intro safe w h clean
  have enough := Nat.le_of_not_gt (show ¬(credited b.positions b.needs M).length < t.minSurvivors from safe)
  obtain ⟨q,cost,ok⟩ := restrict_positions (C w) eval E (τ w) (z w) (declared w) b.positions
    (fun i => (b.needs i).all fun j => !M j) (valid w) (full w h clean) (pouw w h clean)
  unfold credited at enough
  exact ⟨q, Nat.le_trans cost (Nat.add_le_add_left (Nat.sub_le_sub_left enough _) _),ok⟩

/-- An alternative when we can locate distinct computed sources for
    surviving bits alone. The budget counts all actual computed gates.
    This proof needs no hypothesis about the excluded positions. -/
theorem accounting_of_matches {W Seed : Type} {u : Nat} (pairs : List Seed) (b : Batch Pos Block) (t : Target) (M : Block → Bool)
    (one spotError workError : Seed → Prop)
    (spot : ¬b.harmful t M ∨
      hits pairs one ≤ t.error.allowance pairs.length + hits pairs spotError)
    (C : Seed → CircuitDescription Op)
    (eval : ∀ {n}, Op n → Bits n → Bool) (E : W → Prop)
    (τ : ∀ w, W → (C w).Trace) (declared : Seed → W → Pos → Bool)
    (budget : ∀ w, (C w).computedGates.length ≤ u + t.minSurvivors)
    (valid : ∀ w a, E a → ∀ g, (C w).correctAt eval (τ w a) g)
    (pouw : ∀ w, one w → ¬workError w →
      Matches E (τ w) (declared w) (· ∈ (C w).computedGates) (· ∈ credited b.positions b.needs M))
    (separate : ∀ w, one w → ¬workError w →
      DistinctOn E (declared w) (credited b.positions b.needs M)) :
    hits pairs (fun w => one w ∧
      ¬((given (C w) (τ w) (declared w) (credited b.positions b.needs M)) ⟶[eval,E,u] (τ w))) ≤
      t.error.allowance pairs.length + hits pairs spotError + hits pairs workError := by
  apply combine pairs t spot
  intro safe w h clean
  have enough := Nat.le_of_not_gt (show ¬(credited b.positions b.needs M).length < t.minSurvivors from safe)
  obtain ⟨r,used,unique,inside,ok⟩ := joint (C w) eval E (τ w) (declared w) (valid w)
    (C w).computedGates _ (pouw w h clean) (separate w h clean)
  have cost := charge (C w) (C w).computedGates ((List.nodup_finRange _).filter _) r unique inside
  have length := congrArg List.length used
  rw [List.length_map] at length
  have cap := budget w
  exact rebuild_trace eval (C w) E (τ w) (declared w) _ r used (by omega) ok

/-- One public budget u for all eligible openings of d. SPOT and PoUW
    refer to the same x. The block type and cost c x can vary with x. -/
theorem private_accounting {W Seed X D : Type} {B : X → Type} {u : Nat}
    (pairs : List Seed) (t : Target) (opens : D → X → Prop) (d : D) (eligible : X → Prop)
    (b : ∀ x, Batch Pos (B x)) (M : ∀ x, B x → Bool) (c : X → Nat)
    (one spotError workError : Seed → Prop)
    (spot : hits pairs (fun w => one w ∧
        ¬∃ x, opens d x ∧ eligible x ∧ ¬(b x).harmful t (M x)) ≤
      t.error.allowance pairs.length + hits pairs spotError)
    (budget : ∀ x, opens d x → eligible x →
      c x + ((b x).positions.length - t.minSurvivors) ≤ u)
    (C : Seed → CircuitDescription Op)
    (eval : ∀ {n}, Op n → Bits n → Bool) (E : W → Prop)
    (τ : ∀ w, W → (C w).Trace) (z declared : X → Seed → W → Pos → Bool)
    (valid : ∀ w a, E a → ∀ g, (C w).correctAt eval (τ w a) g)
    (full : ∀ x, opens d x → eligible x → ∀ w, one w → ¬workError w →
      (given (C w) (τ w) (z x w) (b x).positions) ⟶[eval,E,c x] (τ w))
    (pouw : ∀ x, opens d x → eligible x → ∀ w, one w → ¬workError w →
      ∀ i ∈ credited (b x).positions (b x).needs (M x), ∀ a, E a → declared x w a i = z x w a i) :
    hits pairs (fun w => one w ∧ ¬∃ x, opens d x ∧ eligible x ∧ ¬(b x).harmful t (M x) ∧
      ((given (C w) (τ w) (declared x w) (credited (b x).positions (b x).needs (M x)))
        ⟶[eval,E,u] (τ w))) ≤
      t.error.allowance pairs.length + hits pairs spotError + hits pairs workError := by
  by_cases ok : ∃ x, opens d x ∧ eligible x ∧ ¬(b x).harmful t (M x)
  · obtain ⟨x,hx,h,safe⟩ := ok
    refine Nat.le_trans (hits.mono pairs ?_) (accounting pairs (b x) t (M x)
      one spotError workError (.inl safe) C eval E τ (z x) (declared x) valid
      (full x hx h) (pouw x hx h))
    rintro w ⟨yes,fail⟩
    refine ⟨yes,?_⟩
    rintro ⟨q,cost,correct⟩
    exact fail ⟨x,hx,h,safe,q,Nat.le_trans cost (budget x hx h),correct⟩
  · exact Nat.le_trans (hits.mono pairs (fun _ h => ⟨h.1,ok⟩))
      (Nat.le_trans spot (Nat.le_add_right _ _))

end Verity.Compute
