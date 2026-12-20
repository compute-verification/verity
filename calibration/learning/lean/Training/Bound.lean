import Policy

/- Only the declared circuit and its policy are needed for this count.
   The decoder argument supplying localCap is in Training.Cost. -/
set_option autoImplicit false
namespace Verity.Learning.Training
open CircuitDescription
variable {Op : Nat → Type} {n : Nat} (d : CircuitDescription Op) (group : d.Gate → Fin n)

abbrev Words := List (List d.Gate)

def bits (U : Words d) := U.flatten.eraseDups

/-- Each gate of a MAC carries that MAC's operand list. Other gates carry [].
    A gate contributes at most once even when several operands match. -/
def touches (ports : d.Gate → Words d) (U : Words d) (g : d.Gate) : Bool :=
  (ports g).any fun u => U.contains u

/-- Geometry only. S contains whole selected operands visible together.
    Charge at most r MAC gates per distinct source, plus exceptions per block.
    If a split MAC has no locally visible selected operand, all its gates in
    this block must be exceptions. -/
def Packing (see : Fin n → d.Gate → Prop) (ports : d.Gate → Words d) (U : Words d)
    (r : Nat) (miss : Fin n → Nat) : Prop :=
  ∀ j, ∃ S : Words d, S ⊆ U ∧ (∀ g ∈ bits d S, see j g) ∧
    let work := (d.groupGates group j).filter (touches d ports U)
    (work.filter (touches d ports S)).length ≤ r * (bits d S).length ∧
    (work.filter fun g => !touches d ports S g).length ≤ miss j

private theorem partition (js : List (Fin n)) (distinct : js.Nodup) :
    (js.flatMap (d.groupGates group)).Nodup := by
  induction js with
  | nil => simp
  | cons i js ih =>
    obtain ⟨fresh,tail⟩ := List.nodup_cons.mp distinct
    rw [List.flatMap_cons,List.nodup_append]
    refine ⟨(List.nodup_finRange _).filter _,ih tail,?_⟩
    intro a ha b hb eq
    subst b
    obtain ⟨j,hj,mem⟩ := List.mem_flatMap.mp hb
    have h := (d.mem_groupGates group i a).mp ha
    have same := h.2.symm.trans ((d.mem_groupGates group j a).mp mem).2
    exact fresh (same.symm ▸ hj)

private theorem count (test : d.Gate → Bool) :
    (((List.finRange d.size).filter d.computed).filter test).length =
    ((List.finRange n).map fun j => ((d.groupGates group j).filter test).length).sum := by
  let all := (List.finRange n).flatMap (d.groupGates group)
  have same (g : d.Gate) : g ∈ all.filter test ↔ g ∈ ((List.finRange d.size).filter d.computed).filter test := by
    simp [all,d.mem_groupGates,and_comm]
  have one : (all.filter test).Nodup :=
    (partition d group _ (List.nodup_finRange n)).filter _
  have two : (((List.finRange d.size).filter d.computed).filter test).Nodup := ((List.nodup_finRange _).filter _).filter _
  have eq := Nat.le_antisymm
    (two.length_le_of_subset (fun {g} h => (same g).mpr h))
    (one.length_le_of_subset (fun {g} h => (same g).mp h))
  rw [eq]
  simp only [all,List.filter_flatMap,List.length_flatMap]

variable {ports : d.Gate → Words d} {p q r G : Nat}
  {miss budget : Fin n → Nat} {see : Fin n → d.Gate → Prop} {U : Words d}

/-- Every charged gate belongs to precisely one block, even for split MACs. -/
theorem sum_blocks
    (coverage : G ≤ (((List.finRange d.size).filter d.computed).filter (touches d ports U)).length)
    (geometry : Packing d group see ports U r miss)
    (localCap : ∀ j S, S ⊆ U → (∀ g ∈ bits d S, see j g) →
      p * (bits d S).length ≤ q * budget j) :
    p * G ≤ p * ((List.finRange n).map miss).sum +
      r * q * ((List.finRange n).map budget).sum := by
  rw [count d group] at coverage
  refine Nat.le_trans (Nat.mul_le_mul_left p coverage) ?_
  generalize List.finRange n = js
  induction js with
  | nil => simp
  | cons j js ih =>
    obtain ⟨S,sub,seen,used,rest⟩ := geometry j
    have bitsBound := localCap j S sub seen
    let work := (d.groupGates group j).filter (touches d ports U)
    have split := (List.filter_append_perm (touches d ports S) work).length_eq
    rw [List.length_append] at split
    have workBound : work.length ≤ miss j + r * (bits d S).length := by
      rw [Nat.add_comm,← split]
      exact Nat.add_le_add used rest
    have step := Nat.mul_le_mul_left p workBound
    rw [Nat.mul_add,Nat.mul_left_comm p r] at step
    have right := Nat.mul_le_mul_left r bitsBound
    rw [← Nat.mul_assoc r q] at right
    simp only [List.map_cons,List.sum_cons,Nat.mul_add]
    unfold work at step
    omega

/-- Convert the sum of import budgets to actual gate count at rate a/b. -/
theorem occupied_gates {a b : Nat}
    (total : p * G ≤ p * ((List.finRange n).map miss).sum +
      r * q * ((List.finRange n).map budget).sum)
    (cap : ∀ j, b * budget j ≤ a * (d.groupGates group j).length) :
    b * (p * G) ≤ b * (p * ((List.finRange n).map miss).sum) +
      r * q * (a * ((List.finRange d.size).filter d.computed).length) := by
  have add (js : List (Fin n)) :
      b * (js.map budget).sum ≤ a * (js.map fun j => (d.groupGates group j).length).sum := by
    induction js with
    | nil => simp
    | cons j js ih =>
      simp only [List.map_cons,List.sum_cons,Nat.mul_add]
      exact Nat.add_le_add (cap j) ih
  have size := count d group (fun _ => true)
  have all (l : List d.Gate) : l.filter (fun _ => true) = l := List.filter_eq_self.mpr (by simp)
  simp only [all] at size
  have h := Nat.mul_le_mul_left b total
  rw [Nat.mul_add,Nat.mul_left_comm b (r*q)] at h
  rw [size]
  exact Nat.le_trans h (Nat.add_le_add_left (Nat.mul_le_mul_left _ (add _)) _)

/-- Core entry point. Supply the per-block price bound for the chosen
    visibility relation. Count imports by source and cost by occupied gate. -/
theorem policy_cost {a b : Nat} (reg : d.Gate → Bool)
    (coverage : G ≤ (((List.finRange d.size).filter d.computed).filter (touches d ports U)).length)
    (geometry : Packing d group see ports U r miss)
    (localCap : ∀ j S, S ⊆ U → (∀ g ∈ bits d S, see j g) →
      p * (bits d S).length ≤ q * (d.chargedSources reg group j).length)
    (cap : ∀ j, b * (d.chargedSources reg group j).length ≤ a * (d.groupGates group j).length) :
    b * (p * G) ≤ b * (p * ((List.finRange n).map miss).sum) +
      r * q * (a * ((List.finRange d.size).filter d.computed).length) :=
  occupied_gates d group (budget := fun j => (d.chargedSources reg group j).length)
    (sum_blocks d group coverage geometry localCap) cap

end Verity.Learning.Training
