module

public import Definitions.Model.Resources
public import Definitions.Model.Amounts
public import Proofs.Model.Argument
public import Proofs.ResourceAccounting.Actual.Outside
public import Proofs.Model.Witness

/-!
# Resources: the proofs

What a set of gates uses and what its complement uses add to what the computation uses (`used_add_compl`), which
is `OutsideBounded`. The three quantities are the model's own: work is the priced sum over a region (`used_work`),
bits held the width of a state (`used_held`) and bits delivered the widths read from outside at each tick
(`used_delivered`), so `Limits` is the compute rate, memory and `delivered_le_of_wires`, and the amounts of
`Definitions.Model.Amounts` are sets in the quantities at a window (`workAtLeast_eq`, `heldAtLeast_eq`,
`registeredHeldAtLeast_eq`, `carriedAtMost_eq`, `registeredDeliveredAtLeast_eq`, `deliveredAtMost_eq`). What a
location carries across a tick is among what it holds (`carried_le_held`).

`Exhausted` is `Needs` at what `OutsideBounded` leaves: a prohibited computation within the limits needs more
outside a part than the limit less the part's use. What the prohibited computations need passes to fewer
computations and to smaller amounts (`Needs.mono`).
-/

@[expose] public section

namespace Verity.SecurityProofs

open Verity ResourceAccounting ResourceAccounting.SecurityProofs.Actual Finset Verity.Security
  Verity.Security.Witness

open scoped ENNReal

universe v

section Used

variable {L E : Type*}

theorem used_add_compl (q : Quantity L E) (M : Computation L E) (G : Finset (Fin M.run.A.N)) :
    q.used M G + q.used M Gᶜ = q.used M univ :=
  sum_add_sum_compl G _

theorem used_work (X : Finset L) (a b : ℕ) (M : Computation L E) (G : Finset (Fin M.run.A.N)) :
    (Quantity.work X a b).used M G = M.run.A.work M.usage.π (M.run.A.region X (Set.Ico a b) ∩ G) := by
  change ∑ g ∈ G, (if g ∈ M.run.A.region X (Set.Ico a b) then M.usage.π g else 0) =
    ∑ g ∈ M.run.A.region X (Set.Ico a b) ∩ G, M.usage.π g
  rw [sum_ite_mem, inter_comm]

theorem used_held (X : Finset L) (t : ℕ) (M : Computation L E) (G : Finset (Fin M.run.A.N)) :
    (Quantity.held X t).used M G = M.run.A.width (M.run.state X t ∩ G) := by
  change ∑ g ∈ G, (if g ∈ M.run.state X t then M.run.A.w g else 0) = ∑ g ∈ M.run.state X t ∩ G, M.run.A.w g
  rw [sum_ite_mem, inter_comm]

open Classical in
theorem used_carried (X : Finset L) (t : ℕ) (M : Computation L E) (G : Finset (Fin M.run.A.N)) :
    (Quantity.carried X t).used M G = M.run.A.stateIn X t G := by
  change ∑ g ∈ G, (if g ∈ (M.run.A.into (M.run.A.region X (Set.Ici t))).filter fun a => M.run.A.x a ∈ X
      then M.run.A.w g else 0) =
    ∑ g ∈ ((M.run.A.into (M.run.A.region X (Set.Ici t))).filter fun a => M.run.A.x a ∈ X) ∩ G, M.run.A.w g
  rw [sum_ite_mem, inter_comm]

/-- What a location carries across a tick is among what it holds there. -/
theorem carried_le_held (X : Finset L) (t : ℕ) (S : Part L E) (Z : ℕ) :
    (Quantity.held X t).OutsideAtMost S Z ⊆ (Quantity.carried X t).OutsideAtMost S Z := by
  classical
  intro M hM
  refine le_trans (sum_le_sum fun g _ => ?_) (show (Quantity.held X t).used M (S M)ᶜ ≤ Z from hM)
  change (if g ∈ (M.run.A.into (M.run.A.region X (Set.Ici t))).filter fun a => M.run.A.x a ∈ X
      then M.run.A.w g else 0) ≤ if g ∈ M.run.state X t then M.run.A.w g else 0
  split_ifs with h1 h2
  · exact le_rfl
  · refine absurd ?_ h2
    obtain ⟨hai, hxa⟩ := mem_filter.1 h1
    simp only [Actual.Run.state, mem_filter, mem_univ, true_and]
    exact Or.inr ⟨hai, hxa⟩
  · exact Nat.zero_le _
  · exact le_rfl

theorem used_delivered [DecidableEq L] (X : Finset L) (a b : ℕ) (M : Computation L E)
    (G : Finset (Fin M.run.A.N)) :
    (Quantity.delivered X a b).used M G = ∑ t ∈ Finset.Ico a b,
      M.run.A.width (((M.run.A.into (M.run.A.region X (Set.Ico t (t + 1)))).filter
        fun g => M.run.A.x g ∉ X) ∩ G) := by
  change ∑ g ∈ G, ∑ t ∈ Finset.Ico a b,
      (if g ∈ (M.run.A.into (M.run.A.region X (Set.Ico t (t + 1)))).filter fun g => M.run.A.x g ∉ X
        then M.run.A.w g else 0) =
    ∑ t ∈ Finset.Ico a b,
      ∑ g ∈ ((M.run.A.into (M.run.A.region X (Set.Ico t (t + 1)))).filter fun g => M.run.A.x g ∉ X) ∩ G,
        M.run.A.w g
  rw [sum_comm]
  exact sum_congr rfl fun t _ => by rw [sum_ite_mem, inter_comm]

end Used

section Amounts

variable {L E : Type*} (F : Frame L) (i : Fin F.n) (j : Fin F.cuts.J)

theorem workAtLeast_eq (x : ℕ) :
    (WorkAtLeast F i j x : Set (Computation L E)) = (F.work i j).AtLeast Computation.declared x := by
  ext M
  change _ ↔ x ≤ (Quantity.work (F.server i) (F.cuts.τ j.castSucc) (F.cuts.τ j.succ)).used M M.declared
  rw [used_work]
  rfl

theorem heldAtLeast_eq (x : ℕ) :
    (HeldAtLeast F i j x : Set (Computation L E)) = (F.held i j).AtLeast Computation.declared x := by
  ext M
  change _ ↔ x ≤ (Quantity.held (F.server i) (F.cuts.τ j.castSucc)).used M M.declared
  rw [used_held]
  rfl

theorem registeredHeldAtLeast_eq (x : ℕ) :
    (RegisteredHeldAtLeast F i j x : Set (Computation L E)) = (F.held i j).AtLeast Computation.registered x := by
  ext M
  change _ ↔ x ≤ (Quantity.held (F.server i) (F.cuts.τ j.castSucc)).used M M.registered
  rw [used_held]
  rfl

theorem carriedAtMost_eq [DecidableEq L] (s : ℕ) :
    (CarriedAtMost F i j s : Set (Computation L E)) = (F.carried i j).OutsideAtMost Computation.registered s := by
  ext M
  change _ ↔ (Quantity.carried (F.server i) (F.cuts.τ j.castSucc)).used M M.registeredᶜ ≤ s
  rw [used_carried]
  rfl

theorem registeredDeliveredAtLeast_eq [DecidableEq L] (x : ℕ) :
    (RegisteredDeliveredAtLeast F i j x : Set (Computation L E)) =
      (F.delivered i j).AtLeast Computation.registered x := by
  ext M
  change _ ↔ x ≤ (Quantity.delivered (F.server i) (F.cuts.τ j.castSucc) (F.cuts.τ j.succ)).used M M.registered
  rw [used_delivered]
  rfl

theorem deliveredAtMost_eq [DecidableEq L] (y : ℕ) :
    (DeliveredAtMost F i j y : Set (Computation L E)) = (F.delivered i j).AtMost y := by
  ext M
  change _ ↔ (Quantity.delivered (F.server i) (F.cuts.τ j.castSucc) (F.cuts.τ j.succ)).used M univ ≤ y
  rw [used_delivered]
  rfl

end Amounts

theorem Needs.mono {L E : Type*} {ι : Type*} {q : ι → Quantity L E} {S : ι → Part L E} {Z Z' : ι → ℕ}
    {D D' B : Set (Computation L E)} (h : Needs q S Z' D' B) (hZ : ∀ k, Z k ≤ Z' k) (hD : D ⊆ D') :
    Needs q S Z D B := by
  intro M hM
  obtain ⟨k, hk⟩ := h M ⟨hD hM.1, hM.2⟩
  exact ⟨k, fun hle => hk (le_trans (show (q k).used M (S k M)ᶜ ≤ Z k from hle) (hZ k))⟩

/-- A limit on a quantity bounds it outside every part. -/
theorem atMost_subset_outsideAtMost {L E : Type*} (q : Quantity L E) (S : Part L E) (Y : ℕ) :
    q.AtMost Y ⊆ q.OutsideAtMost S Y := by
  intro M hM
  change ∑ g ∈ (S M)ᶜ, q.charge M g ≤ Y
  exact (sum_le_sum_of_subset (subset_univ _)).trans hM

theorem OutsideBounded : Guarantees.OutsideBounded := by
  intro L E q S Y X M hM
  have hY : q.used M univ ≤ Y := hM.1
  have hX : X ≤ q.used M (S M) := hM.2
  have h := used_add_compl q M (S M)
  change q.used M (S M)ᶜ ≤ Y - X
  omega

theorem work_atMost {L E : Type*} (hw : Hardware L E) {X : Finset L} (hX : X ∈ hw.units) (a b : ℕ) :
    WorkWithin hw ⊆ (Quantity.work X a b).AtMost (hw.compute X * (b - a)) := by
  intro M hM
  change (Quantity.work X a b).used M univ ≤ _
  rw [used_work, inter_univ]
  exact hM X hX a b

theorem held_atMost {L E : Type*} (hw : Hardware L E) {X : Finset L} (hX : X ∈ hw.units) (t : ℕ) :
    HeldWithin hw ⊆ (Quantity.held X t).AtMost (hw.M X) := by
  intro M hM
  change (Quantity.held X t).used M univ ≤ _
  rw [used_held, inter_univ]
  exact hM X hX t

theorem Limits : Guarantees.Limits := by
  intro L E _ _ hw X a b
  refine ⟨fun hX => work_atMost hw hX a b, fun hX => held_atMost hw hX a, fun M hM => ?_⟩
  · change (Quantity.delivered X a b).used M univ ≤ _
    rw [used_delivered]
    simp only [inter_univ]
    refine (le_of_eq (sum_congr rfl fun t _ => ?_)).trans (delivered_le_of_wires M.run.A hM.1 hM.2 X a b)
    congr

theorem Exhausted : Guarantees.Exhausted := by
  intro L E ι q S Y X D B hlim hneed M hD hX hB
  obtain ⟨k, hk⟩ := hneed M ⟨hD, hB⟩
  exact hk (OutsideBounded (q k) (S k) (Y k) (X k) ⟨hlim k hD, hX k⟩)

theorem Exhausted_honest : Guarantees.Exhausted_honest := by
  have hW := Witness.served_work 0 0
  have hS := Witness.served_held 0 0
  rw [workAtLeast_eq] at hW
  rw [heldAtLeast_eq] at hS
  refine ⟨Witness.served_feasible, hW, hS, ?_⟩
  change 1 ≤ (Quantity.delivered {true} 0 1).used served served.declared
  rw [used_delivered]
  exact (Witness.delivered_univ 0 0).ge

theorem Exhausted_nontrivial : Guarantees.Exhausted_nontrivial := by
  have hr : run.region {true} (Set.Ico 0 1) = {3} := by
    rw [Witness.region_eq _ (show (0 : ℕ) ∈ Set.Ico 0 1 from ⟨le_rfl, Nat.one_pos⟩)]
    decide
  refine ⟨Witness.feasible, fun h => ?_, fun h => ?_⟩
  · have h1 : 1 ≤ (Quantity.work {true} 0 1).used trained trained.declared := h
    rw [used_work] at h1
    change 1 ≤ run.work usage.π (run.region {true} (Set.Ico 0 1) ∩ ∅) at h1
    rw [hr] at h1
    revert h1
    decide
  · have h1 : (Quantity.work {true} 0 1).used trained trained.declaredᶜ ≤ 1 - 1 := h
    rw [used_work] at h1
    change run.work usage.π (run.region {true} (Set.Ico 0 1) ∩ (∅ : Finset (Fin 4))ᶜ) ≤ 1 - 1 at h1
    rw [hr] at h1
    revert h1
    decide

end Verity.SecurityProofs
