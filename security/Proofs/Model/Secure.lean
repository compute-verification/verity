module

public import Definitions.Model.Secure
public import Proofs.Slowdown.Secure

/-!
# The model's statements at what is shared and at work alone: the proofs

`TrainingBounded` is `Secure` at the shared amounts the policy's clause gives. `WorkBounded` reads the compute rate
alone: every counted multiplication of a reference training algorithm is placed in a window of the frame, and each
window holds at most the unaccounted work (`card_missed_le`), so no partition of the algorithm and no training bound
is needed. `MemoryBounded` is the covered windows' half of `Secure`'s proof (`card_le_covered_add_missed`) where no
window is missed, which reads nothing of compute.
-/

@[expose] public section

namespace Slowdown.SecurityProofs

open Verity ResourceAccounting ResourceAccounting.SecurityProofs.Actual Finset Slowdown.Security

theorem TrainingBounded : Guarantees.TrainingBounded := by
  intro L E _ _ F x_s x_b x_w y_b hw tb sh Y hOn htb hY M hH hA hS ⟨sh', c, emb, T, start, hT, hc⟩
  exact Secure F x_s x_b x_w y_b hw tb sh Y hOn htb hY M ⟨hH, hA⟩ ⟨c, emb, T, start, hS sh' c emb T start hT, hc⟩

theorem WorkBounded : Guarantees.WorkBounded := by
  classical
  intro L E _ F x_w hw tb sh Y hOn hF hY M hW hA hS ⟨sh', c, emb, T, start, hT', hlt⟩
  have hT := hS sh' c emb T start hT'
  have hΦ : ∀ i, hw.compute (F.server i) ≤ F.Φ hw := fun i =>
    le_sup (f := fun i => hw.compute (F.server i)) (mem_univ i)
  have hcount : _ ≤ F.unaccountedWork hw F.missed x_w sh :=
    card_missed_le M.run.A F.n F.server M.registered M.registered_input F.t F.cuts hw.compute
      M.usage.π (F.Φ hw) x_w sh.o_w M.declared c emb T F.missed hW hOn hΦ hT.load (fun i j _ => hA i j)
      hT.shared_work
  have hall : T.M ⊆ T.M.filter fun g => ∃ i j, finProdFinEquiv (i, j) ∈ F.missed ∧
      emb.emb g ∈ M.run.A.region (F.server i) (Set.Ico (F.cuts.τ j.castSucc) (F.cuts.τ j.succ)) := by
    intro g hg
    have hin : emb.emb g ∈ M.run.A.region (univ.biUnion F.server) (Set.Iio F.t) := by
      by_contra h
      have h1 : (M.run.A.cut (M.run.A.region (univ.biUnion F.server) (Set.Iio F.t))).isInput (emb.emb g) = true :=
        cut_isInput_of_not_mem M.run.A h
      have h2 : (M.run.A.cut (M.run.A.region (univ.biUnion F.server) (Set.Iio F.t))).isInput (emb.emb g) = false :=
        (emb.isInput_emb g).trans (mem_filter.1 (T.M_computed hg)).2
      exact absurd (h1.symm.trans h2) (by simp)
    obtain ⟨hc, hx, ht⟩ := (mem_region M.run.A).1 hin
    obtain ⟨i, -, hi⟩ := mem_biUnion.1 hx
    obtain ⟨j, hj⟩ := cuts_exists_mem F.cuts (Set.mem_Iio.1 ht)
    exact mem_filter.2 ⟨hg, i, j, hF ▸ mem_univ _, (mem_region M.run.A).2 ⟨hc, hi, hj⟩⟩
  have h2 : (T.M.card : ℝ) ≤ Y :=
    (Nat.cast_le.2 ((card_le_card hall).trans hcount)).trans (by rw [hF]; exact hY)
  exact absurd h2 (not_le.2 hlt)

theorem MemoryBounded : Guarantees.MemoryBounded := by
  classical
  intro L E _ _ F x_s x_b y_b hw tb sh Y hOn htb hF hvalid hY M hC hMem hL hA hS ⟨sh', c, emb, T, start, hT', hlt⟩
  have h := card_le_covered_add_missed F x_s x_b y_b hw tb sh hOn htb (fun _ => hvalid) M hC hMem hL
    (fun i j _ => hA i j) (hS sh' c emb T start hT')
  have h0 : (T.M.filter fun g => ∃ i j, finProdFinEquiv (i, j) ∈ F.missed ∧
      emb.emb g ∈ M.run.A.region (F.server i) (Set.Ico (F.cuts.τ j.castSucc) (F.cuts.τ j.succ))) = ∅ :=
    filter_eq_empty_iff.2 fun g _ ⟨i, j, hu, _⟩ => by simp [hF] at hu
  have h1 : (T.M.card : ℝ) ≤ tb.bound (F.n * F.cuts.J) (F.unaccounted hw x_s x_b y_b sh : ℕ) := by
    simpa [h0, hF] using h
  exact absurd (h1.trans hY) (not_le.2 hlt)

end Slowdown.SecurityProofs
