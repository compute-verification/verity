module

public import verity.circuits.Query

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false
namespace Verity.CircuitDescription
variable {Op : Nat → Type} (d : CircuitDescription Op) {n : Nat}

def blockGates (blockOf : d.Gate → Fin n) (j : Fin n) : List d.Gate :=
  (List.finRange d.size).filter fun g => d.computed g && blockOf g == j

/-- An inference block pays once per distinct external source, even if
    several operations read it. Only registered primary inputs are free. -/
def chargedSources (registered : d.Gate → Bool) (blockOf : d.Gate → Fin n) (j : Fin n) :=
  let sources := (d.blockGates blockOf j).flatMap d.sources
  (sources.filter fun g => if d.computed g then blockOf g != j else !registered g).eraseDups

private def within (reg : d.Gate → Bool) (blockOf : d.Gate → Fin n) (c k : Nat) (j : Fin n) :=
  (d.blockGates blockOf j).length ≤ c && (d.chargedSources reg blockOf j).length ≤ k

/-- Reference policy on the expansion. The parent separately establishes
    agreement with θ. -/
def policy (registered : d.Gate → Bool) (blockOf : d.Gate → Fin n) (c k : Nat) : Bool :=
  (List.finRange n).all (d.within registered blockOf c k)

theorem mem_blockGates (blockOf : d.Gate → Fin n) (j : Fin n) (g : d.Gate) :
    g ∈ d.blockGates blockOf j ↔ d.computed g = true ∧ blockOf g = j := by
  simp [blockGates]

theorem policy_iff (registered : d.Gate → Bool) (blockOf : d.Gate → Fin n) (c k : Nat) :
    d.policy registered blockOf c k = true ↔
      ∀ j, (d.blockGates blockOf j).length ≤ c ∧ (d.chargedSources registered blockOf j).length ≤ k := by
  simp [policy, within]

theorem mem_chargedSources (registered : d.Gate → Bool) (blockOf : d.Gate → Fin n)
    (j : Fin n) (g : d.Gate) :
    g ∈ d.chargedSources registered blockOf j ↔
      (∃ h, (d.computed h = true ∧ blockOf h = j) ∧ g ∈ d.sources h) ∧
      (if d.computed g then blockOf g ≠ j else registered g = false) := by
  cases e : d.computed g <;> simp [chargedSources, mem_blockGates, List.mem_flatMap, e]

theorem chargedSources_nodup (registered : d.Gate → Bool) (blockOf : d.Gate → Fin n) (j : Fin n) :
    (d.chargedSources registered blockOf j).Nodup := by
  suffices ∀ xs : List d.Gate, xs.eraseDups.Nodup from this _
  intro xs
  induction xs using (measure List.length).wf.induction with
  | h xs ih =>
    cases xs with
    | nil => simp
    | cons a ys =>
      rw [List.eraseDups_cons, List.nodup_cons]
      exact ⟨by simp, ih _ (Nat.lt_succ_of_le (List.length_filter_le ..))⟩

/-- A partition only groups computations. Renaming the blocks or adding
    empty ones leaves the policy unchanged. Only inputs use registration. -/
theorem policy_congr {m : Nat} {r s : d.Gate → Bool}
    (a : d.Gate → Fin n) (b : d.Gate → Fin m) (c k : Nat)
    (inputs : ∀ g, d.computed g = false → r g = s g)
    (blocks : ∀ g h, d.computed g = true → d.computed h = true → (a g = a h ↔ b g = b h)) :
    d.policy r a c k = d.policy s b c k := by
  have used {l : Nat} (f : d.Gate → Fin l) (reg : d.Gate → Bool) :
      d.policy reg f c k = true ↔ ∀ g, d.computed g = true → d.within reg f c k (f g) = true := by
    simp only [policy,List.all_eq_true,List.mem_finRange,forall_const]
    refine ⟨fun ok g _ => ok _,fun ok j => ?_⟩
    by_cases h : d.blockGates f j = []
    · simp [within,chargedSources,h]
    obtain ⟨g,mem⟩ := List.exists_mem_of_ne_nil _ h
    obtain ⟨yes,rfl⟩ := (d.mem_blockGates ..).mp mem
    exact ok g yes
  apply Bool.eq_iff_iff.mpr
  rw [used,used]
  refine forall_congr' fun g => forall_congr' fun hg => ?_
  have eq (h) (e : d.computed h = true) : (a h == a g) = (b h == b g) :=
    Bool.eq_iff_iff.mpr (by simp only [beq_iff_eq,blocks h g e hg])
  have same : d.blockGates a (a g) = d.blockGates b (b g) := by
    apply congrArg (List.finRange d.size).filter
    funext h
    cases e : d.computed h with
    | true => exact eq h e
    | false => rfl
  have external : (fun h => if d.computed h then a h != a g else !r h) =
      (fun h => if d.computed h then b h != b g else !s h) := by
    funext h
    cases e : d.computed h with
    | true => simp [bne,eq h e]
    | false => simp [inputs h e]
  simp only [within,chargedSources,same,external]
  rfl

private theorem prefixGate {e : CircuitDescription Op} (growth : d.grows e) (h : d.size ≤ e.size)
    (g : d.Gate) : e.computed (g.castLE h) = d.computed g ∧
      e.sources (g.castLE h) = (d.sources g).map (Fin.castLE h) := by
  obtain ⟨_,eq,_⟩ := growth
  unfold computed sources
  rw [← eq]
  cases d.gate g <;> simp [List.map_ofFn,Function.comp_def]

/-- An old block can keep its two bounds when no appended operation
    joins it. Registration and block labels are restricted from the same
    global assignment. An old gate used by a new block is still charged
    to the new block. -/
theorem reuse {e : CircuitDescription Op} (growth : d.grows e) (reg : e.Gate → Bool) (blockOf : e.Gate → Fin n)
    (j : Fin n) (closed : ∀ g ∈ e.blockGates blockOf j, g.val < d.size) :
    ∃ h : d.size ≤ e.size,
    let old := fun g : d.Gate => g.castLE h
    (e.blockGates blockOf j).length ≤ (d.blockGates (blockOf ∘ old) j).length ∧
    (e.chargedSources reg blockOf j).length ≤
      (d.chargedSources (reg ∘ old) (blockOf ∘ old) j).length := by
  let h := growth.choose
  refine ⟨h,?_⟩
  intro old
  have same := d.prefixGate growth h
  have gates : e.blockGates blockOf j ⊆ (d.blockGates (blockOf ∘ old) j).map old := by
    intro i mem
    let g : d.Gate := ⟨i.val,closed i mem⟩
    refine List.mem_map.mpr ⟨g, (d.mem_blockGates _ _ _).mpr ?_, rfl⟩
    rw [← (same g).1]
    exact (e.mem_blockGates _ _ _).mp mem
  constructor
  · have unique : (e.blockGates blockOf j).Nodup := (List.nodup_finRange _).filter _
    simpa only [List.length_map] using unique.length_le_of_subset gates
  have sub : e.chargedSources reg blockOf j ⊆
      (d.chargedSources (reg ∘ old) (blockOf ∘ old) j).map old := by
    intro i hi
    obtain ⟨⟨t,inside,read⟩,paid⟩ := (e.mem_chargedSources _ _ _ _).mp hi
    obtain ⟨a,ha,rfl⟩ := List.mem_map.mp (gates ((e.mem_blockGates _ _ _).mpr inside))
    rw [(same a).2] at read
    obtain ⟨b,hb,rfl⟩ := List.mem_map.mp read
    rw [(same b).1] at paid
    exact List.mem_map.mpr ⟨b,(d.mem_chargedSources _ _ _ _).mpr
      ⟨⟨a,(d.mem_blockGates _ _ _).mp ha,hb⟩,paid⟩,rfl⟩
  simpa only [List.length_map] using (e.chargedSources_nodup reg blockOf j).length_le_of_subset sub

/-- Each appended operation marks its whole block for rechecking, including
    the old operations of a block that has grown. New primary inputs mark none. -/
private def touched (start : Nat) (blockOf : d.Gate → Fin n) : List (Fin n) :=
  let added := (List.finRange (d.size - start)).map fun i =>
    (⟨start + i.val, by omega⟩ : d.Gate)
  ((added.filter d.computed).map blockOf).eraseDups

/-- Combine a cached prefix verdict with the bounds for each changed block. -/
def incrementalPolicy (start : Nat) (prior : Bool) (reg : d.Gate → Bool)
    (blockOf : d.Gate → Fin n) (c k : Nat) : Bool :=
  prior && (d.touched start blockOf).all (d.within reg blockOf c k)

theorem incrementalPolicy_eq {e : CircuitDescription Op} (growth : d.grows e) (h : d.size ≤ e.size)
    (reg : e.Gate → Bool) (blockOf : e.Gate → Fin n) (c k : Nat) :
    let old := Fin.castLE h
    e.incrementalPolicy d.size (d.policy (reg ∘ old) (blockOf ∘ old) c k) reg blockOf c k =
      e.policy reg blockOf c k := by
  intro old
  apply Bool.eq_iff_iff.mpr
  unfold incrementalPolicy
  rw [Bool.and_eq_true_iff, List.all_eq_true, policy_iff, policy_iff]
  simp only [within, Bool.and_eq_true, decide_eq_true_eq]
  constructor
  · rintro ⟨prior,checked⟩ j
    by_cases mem : j ∈ e.touched d.size blockOf
    · exact checked j mem
    have closed : ∀ g ∈ e.blockGates blockOf j, g.val < d.size := by
      intro g hg
      obtain ⟨op,rfl⟩ := (e.mem_blockGates _ _ _).mp hg
      apply Decidable.byContradiction
      intro bad
      apply mem
      refine List.mem_eraseDups.mpr (List.mem_map.mpr ⟨g,List.mem_filter.mpr ⟨?_,op⟩,rfl⟩)
      exact List.mem_map.mpr ⟨⟨g.val-d.size, by omega⟩,List.mem_finRange _,Fin.ext (by simp;omega)⟩
    obtain ⟨_,a,b⟩ := d.reuse growth reg blockOf j closed
    exact ⟨Nat.le_trans a (prior j).1,Nat.le_trans b (prior j).2⟩
  refine fun full => ⟨?_,fun j _ => full j⟩
  intro j
  have lift (xs : List d.Gate) (ys : List e.Gate) (unique : xs.Nodup)
      (sub : ∀ g ∈ xs, old g ∈ ys) : xs.length ≤ ys.length := by
    have nodup : (xs.map old).Nodup :=
      List.pairwise_map.mpr (unique.imp fun ne eq => ne (Fin.ext (congrArg (@Fin.val e.size) eq)))
    have le := nodup.length_le_of_subset (show xs.map old ⊆ ys from by
      intro x hx
      obtain ⟨g,hg,rfl⟩ := List.mem_map.mp hx
      exact sub g hg)
    simpa using le
  constructor
  · refine Nat.le_trans (lift _ _ ((List.nodup_finRange _).filter _) ?_) (full j).1
    intro g hg
    rw [mem_blockGates,(d.prefixGate growth h g).1]
    exact (d.mem_blockGates _ _ _).mp hg
  · refine Nat.le_trans (lift _ _ (d.chargedSources_nodup ..) ?_) (full j).2
    intro g hg
    obtain ⟨⟨a,inside,read⟩,paid⟩ := (d.mem_chargedSources _ _ _ _).mp hg
    rw [mem_chargedSources,(d.prefixGate growth h g).1]
    refine ⟨⟨old a,?_,?_⟩,paid⟩
    · rw [(d.prefixGate growth h a).1]
      exact inside
    · rw [(d.prefixGate growth h a).2]
      exact List.mem_map_of_mem read

end Verity.CircuitDescription
