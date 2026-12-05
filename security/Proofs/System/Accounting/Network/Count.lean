module

public import Definitions.System.Accounting.Network.Count
public import Proofs.ResourceAccounting.Actual.Outside
public import Proofs.Model.Argument
public import Proofs.Core.Game.Flip

/-!
# The count: the proofs

`CountAtCapacity` is `delivered_le` at each tick of the window, and `CountDelivered` reads the amount off the
attester's record.
`CoveredCount`: a bit delivered on a link with no end at an attester's leaf is on a link of no capacity, so it has
no width.
-/

@[expose] public section

namespace Slowdown.SecurityProofs

open Verity ResourceAccounting ResourceAccounting.SecurityProofs.Actual Slowdown.Security

theorem CountAtCapacity : Guarantees.CountAtCapacity := by
  intro L E _ _ F hw M hM i j
  change M.delivered F i j Finset.univ ≤ F.b hw * F.ω
  unfold Computation.delivered
  simp only [Finset.inter_univ]
  refine (le_of_eq (Finset.sum_congr rfl fun τ _ => ?_)).trans ((delivered_le M.run.A hM (F.server i) _ _).trans
    (Nat.mul_le_mul (Finset.le_sup (f := fun i => linkCapacity hw.ends hw.β (F.server i)) (Finset.mem_univ i))
      (Finset.le_sup (f := F.len) (Finset.mem_univ j))))
  congr

theorem CountDelivered : Guarantees.CountDelivered := by
  intro L E _ α I F i j accept y error h P
  exact Sound.mono (h P) (fun _ ha => ha)
    (fun a (ha : (I.circuit P a).delivered F i j Finset.univ = y a) => le_of_eq ha) le_rfl

/-- Under `Links` and coverage, a gate read across `X`'s boundary on a link with no end at an attester's leaf has
no width. -/
theorem width_eq_zero_of_uncertified {L E : Type*} [Fintype E] (A : Placed L) {ends : E → L × L} {β : E → ℕ}
    {link : Fin A.N → Fin A.N → E} {cert X : Finset L} (hL : A.Links ends β link) (hcov : Covered ends β cert X)
    {g a : Fin A.N} (hag : a ∈ A.reads g) (hgx : A.x g ∈ X) (hax : A.x a ∉ X)
    (hunc : (ends (link g a)).1 ∉ cert ∧ (ends (link g a)).2 ∉ cert) : A.w a = 0 := by
  classical
  have hne : A.x a ≠ A.x g := fun h => hax (h ▸ hgx)
  have hβ : β (link g a) = 0 := by
    unfold Covered uncertifiedLinkCapacity at hcov
    refine Finset.sum_eq_zero_iff.1 hcov (link g a) (Finset.mem_filter.2 ⟨?_, hunc⟩)
    unfold boundary
    refine Finset.mem_filter.2 ⟨Finset.mem_univ _, ?_⟩
    rcases (hL.1 g a hag hne).2 with h | h <;> simp [h, hax, hgx]
  have hle := hL.2 (link g a) (A.x g) (A.t g) (A.t g + 1)
  rw [hβ, Nat.zero_mul] at hle
  have hmem : a ∈ A.readOn link (link g a) (A.x g) (Set.Ico (A.t g) (A.t g + 1)) := by
    simp only [Placed.readOn, Finset.mem_filter, Finset.mem_univ, true_and]
    exact ⟨g, hag, hne, rfl, rfl, Set.mem_Ico.2 ⟨le_rfl, Nat.lt_succ_self _⟩⟩
  exact Nat.le_zero.1 ((Finset.single_le_sum (f := A.w) (fun _ _ => Nat.zero_le _) hmem).trans hle)

theorem CoveredCount : Guarantees.CoveredCount := by
  intro L E _ _ F hw cert i j M hcov hM
  have hL : M.run.A.Links hw.ends hw.β M.usage.link := hM
  unfold Computation.delivered Computation.observed
  refine Finset.sum_le_sum fun t _ => ?_
  rw [Finset.inter_univ]
  refine (Finset.sum_subset (fun a ha => ?_) fun a ha hna => ?_).ge
  · rw [Finset.mem_filter] at ha ⊢
    exact ⟨ha.1, ha.2.1⟩
  rw [Finset.mem_filter] at ha hna
  obtain ⟨hin, hax⟩ := ha
  obtain ⟨-, g, hg, hag⟩ := (mem_into M.run.A).1 hin
  exact width_eq_zero_of_uncertified M.run.A hL hcov hag ((mem_region M.run.A).1 hg).2.1 hax
    ⟨fun h => hna ⟨hin, hax, g, hg, hag, Or.inl h⟩, fun h => hna ⟨hin, hax, g, hg, hag, Or.inr h⟩⟩

end Slowdown.SecurityProofs
