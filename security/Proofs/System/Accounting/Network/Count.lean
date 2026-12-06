module

public import Definitions.System.Accounting.Network.Count
public import Proofs.ResourceAccounting.Actual.Outside
public import Proofs.Model.Argument
public import Proofs.Core.Game.Flip

/-!
# The count: the proofs

`CountAtCapacity` is `delivered_le_of_wires` at each tick of the window, and `CountAttested` is the attester's
honesty (`Attested`) read at one window.
`CoveredCount`: a bit delivered on a link with no end at an attester's leaf is on a link of no capacity, so it has
no width.
-/

@[expose] public section

namespace Verity.Security

open Verity ResourceAccounting

/-- The network attester whose record is what its links delivered, at every transcript of every prover. -/
noncomputable def NetworkAttester.ofEq {L E : Type*} [DecidableEq L] {α : Type} (I : Interaction α (Computation L E))
    (F : Frame L) (hw : Hardware L E) (cert : Finset L) (record : α → Fin F.n → Fin F.cuts.J → ℕ)
    (h : ∀ P a i j, (I.circuit P a).observed F i j hw cert = record a i j) : NetworkAttester I F hw cert :=
  Interaction.Attester.ofEq I _ record fun P a => funext fun i => funext fun j => h P a i j

end Verity.Security

namespace Verity.SecurityProofs

open Verity ResourceAccounting ResourceAccounting.SecurityProofs.Actual Verity.Security

theorem CountAtCapacity : Guarantees.CountAtCapacity := by
  intro L E _ _ F hw M hM i j
  change M.delivered F i j Finset.univ ≤ F.b hw * F.ω
  unfold Computation.delivered
  simp only [Finset.inter_univ]
  refine (le_of_eq (Finset.sum_congr rfl fun τ _ => ?_)).trans
    ((delivered_le_of_wires M.run.A hM.1 hM.2 (F.server i) _ _).trans (Nat.mul_le_mul
      (Finset.le_sup (f := fun i => linkCapacity hw.ends hw.β (F.server i)) (Finset.mem_univ i))
      (Finset.le_sup (f := F.len) (Finset.mem_univ j))))
  congr

theorem CountAttested : Guarantees.CountAttested := by
  intro L E _ α I F hw cert A i j accept P
  exact Sound.mono (Attested I A accept P) (fun _ ha => ha)
    (fun a (ha : (fun i j => (I.circuit P a).observed F i j hw cert) = A.record a) =>
      congrFun (congrFun ha i) j) le_rfl

/-- Within the links and under coverage, a gate read across `X`'s boundary on a link with no end at an attester's
leaf has no width. -/
theorem width_eq_zero_of_uncertified {L E : Type*} [Fintype E] (A : Placed L) {ends : E → L × L} {β : E → ℕ}
    {link : Fin A.N → Fin A.N → E} {cert X : Finset L}
    (hl : ∀ g, ∀ a ∈ A.reads g, A.x a ≠ A.x g →
      ends (link g a) = (A.x a, A.x g) ∨ ends (link g a) = (A.x g, A.x a))
    (hβ : ∀ e y a b, A.width (A.readOn link e y (Set.Ico a b)) ≤ β e * (b - a)) (hcov : Covered ends β cert X)
    {g a : Fin A.N} (hag : a ∈ A.reads g) (hgx : A.x g ∈ X) (hax : A.x a ∉ X)
    (hunc : (ends (link g a)).1 ∉ cert ∧ (ends (link g a)).2 ∉ cert) : A.w a = 0 := by
  classical
  have hne : A.x a ≠ A.x g := fun h => hax (h ▸ hgx)
  have h0 : β (link g a) = 0 := by
    unfold Covered uncertifiedLinkCapacity at hcov
    refine Finset.sum_eq_zero_iff.1 hcov (link g a) (Finset.mem_filter.2 ⟨?_, hunc⟩)
    unfold boundary
    refine Finset.mem_filter.2 ⟨Finset.mem_univ _, ?_⟩
    rcases hl g a hag hne with h | h <;> simp [h, hax, hgx]
  have hle := hβ (link g a) (A.x g) (A.t g) (A.t g + 1)
  rw [h0, Nat.zero_mul] at hle
  have hmem : a ∈ A.readOn link (link g a) (A.x g) (Set.Ico (A.t g) (A.t g + 1)) := by
    simp only [Placed.readOn, Finset.mem_filter, Finset.mem_univ, true_and]
    exact ⟨g, hag, hne, rfl, rfl, Set.mem_Ico.2 ⟨le_rfl, Nat.lt_succ_self _⟩⟩
  exact Nat.le_zero.1 ((Finset.single_le_sum (f := A.w) (fun _ _ => Nat.zero_le _) hmem).trans hle)

theorem CoveredCount : Guarantees.CoveredCount := by
  intro L E _ _ F hw cert i j M hcov hM
  unfold Computation.delivered Computation.observed
  refine Finset.sum_le_sum fun t _ => ?_
  rw [Finset.inter_univ]
  refine (Finset.sum_subset (fun a ha => ?_) fun a ha hna => ?_).ge
  · rw [Finset.mem_filter] at ha ⊢
    exact ⟨ha.1, ha.2.1⟩
  rw [Finset.mem_filter] at ha hna
  obtain ⟨hin, hax⟩ := ha
  obtain ⟨-, g, hg, hag⟩ := (mem_into M.run.A).1 hin
  exact width_eq_zero_of_uncertified M.run.A hM.1 hM.2 hcov hag ((mem_region M.run.A).1 hg).2.1 hax
    ⟨fun h => hna ⟨hin, hax, g, hg, hag, Or.inl h⟩, fun h => hna ⟨hin, hax, g, hg, hag, Or.inr h⟩⟩

end Verity.SecurityProofs
