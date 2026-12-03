module

public import Proofs.Model.Secure
public import Proofs.Slowdown.SecureWitness

/-!
# `WorkBounded`'s and `MemoryBounded`'s witnesses

At the run of `Definitions.Model.Witness`. With its one window missed and every gate the declared circuit's
(`served`), the declared circuit does all the server's work and a reference training algorithm shares its one counted
multiplication with it (`within`), so `WorkBounded`'s count is `1`. With one premise dropped the run is prohibited at
the count: the compute rate (`trained` on a server that does no work), the amount of work (`trained` at work that
accounts for everything), what is shared (`served` at nothing shared) and the count (`served` at the count `0`).

With the window covered, `served` holds the server's one bit and is delivered its link's one, a reference training
algorithm shares at most those two bits with it (`carried`), and `MemoryBounded`'s count is the fit bound's at them.
On a server that carries nothing, or over a link that carries nothing, `trained` is prohibited at the fit bound of
the one bit left.
-/

@[expose] public section

open InferenceOnly

namespace Slowdown.SecurityProofs.SecureWitness

open Verity ResourceAccounting ResourceAccounting.SecurityProofs.Actual Finset Slowdown.Security
  Slowdown.Security.Witness

/-- What is shared when the reference training algorithm's one counted multiplication is the declared circuit's. -/
abbrev within : Shared := ⟨0, 0, 1⟩

/-- A reference training algorithm shares nothing with a declared circuit of no gate. -/
theorem shares_apart {M : Computation Bool Unit} (hd : M.declared = ∅) (F : Frame Bool) (tb : Training) :
    M ∈ SharesAtMost F tb apart := by
  classical
  intro sh' c emb T start hT
  exact ⟨hT.load, hT.prem,
    fun i j _ => by simp [Computation.carries, Placed.stateIn, Circuit.width, hd],
    fun i j _ => by simp [Computation.reads, Circuit.width, hd],
    fun i j _ => Nat.le_of_eq (card_eq_zero.2 (eq_empty_of_forall_notMem fun g hg =>
      notMem_empty _ (hd ▸ (mem_inter.1 (mem_filter.1 hg).2).2)))⟩

theorem trained_shares (I : Finset (Fin (1 * cuts.J))) : trained ∈ SharesAtMost (frame I) fitted apart :=
  shares_apart rfl _ _

/-- The missed window holds one computed gate, so a reference training algorithm shares at most one counted
multiplication with the declared circuit. -/
theorem served_shares : served ∈ SharesAtMost (frame univ) fitted within := by
  classical
  intro sh' c emb T start hT
  refine ⟨hT.load, hT.prem, fun i j h => absurd (mem_univ _) h, fun i j h => absurd (mem_univ _) h,
    fun i j _ => card_le_one.2 fun a ha b hb => emb.emb_inj ?_⟩
  have ha' : emb.emb a ∈ run.region ((frame univ).server i) ((frame univ).span j) :=
    (mem_inter.1 (mem_filter.1 ha).2).1
  have hb' : emb.emb b ∈ run.region ((frame univ).server i) ((frame univ).span j) :=
    (mem_inter.1 (mem_filter.1 hb).2).1
  rw [window_eq] at ha' hb'
  exact (mem_singleton.1 ha').trans (mem_singleton.1 hb').symm

theorem served_trains : Trains (frame univ) served fitted within decl (emb univ) threading (start univ) where
  load := fun _ _ => le_rfl
  prem := fun Q hQ => fit_prem univ Q fun j => gates_eq univ hQ j
  shared_carried := fun i j h => absurd (mem_univ _) h
  shared_read := fun i j h => absurd (mem_univ _) h
  shared_work := fun i j _ => by
    classical
    exact (card_filter_le _ _).trans (by decide +kernel)

/-- The run with every gate the declared circuit's holds the reference training algorithm, its one counted
multiplication the declared circuit's. -/
theorem served_prohibited : served ∈ Prohibited (frame univ) fitted 0 :=
  ⟨within, decl, emb univ, threading, start univ, served_trains, by
    have h : threading.M.card = 1 := by decide +kernel
    rw [h]
    norm_num⟩

/-- The unaccounted work over the one window. -/
theorem work_one (c x : ℕ) (sh : Shared) :
    (frame univ).unaccountedWork (hw c 1 1) univ (fun _ _ => x) sh = c - x + sh.o_w := by
  unfold Frame.unaccountedWork
  rw [Φ_eq]
  simp [len_eq]

/-- What is shared when the declared circuit's gates hold the bit the server carries and the bit its link
delivers. -/
abbrev carried : Shared := ⟨1, 1, 0⟩

/-- The covered window's server carries one bit and reads one from outside, so a reference training algorithm
shares at most those with the declared circuit. -/
theorem served_shares_covered (tb : Training) : served ∈ SharesAtMost (frame ∅) tb carried := by
  classical
  intro sh' c emb T start hT
  refine ⟨hT.load, hT.prem, fun i j _ => ?_, fun i j _ => ?_, fun i j h => absurd h (notMem_empty _)⟩
  · have hj : j = (0 : Fin 1) := Subsingleton.elim _ _
    subst hj
    have key : ∀ a : Fin 4, a ∈ run.into (univ.filter fun g : Fin 4 => 2 ≤ g.val ∧ run.x g ∈ ({true} : Finset Bool)) →
        run.x a ∈ ({true} : Finset Bool) → a ∈ ({0} : Finset (Fin 4)) := by decide
    unfold Computation.carries Placed.stateIn
    refine (width_mono run (inter_subset_left.trans fun a ha => ?_)).trans (by decide : run.width {0} ≤ 1)
    have ha' : a ∈ run.into (run.region {true} (Set.Ici 0)) ∧ run.x a ∈ ({true} : Finset Bool) := by
      have h := ha
      simp only [mem_filter] at h
      exact h
    rw [region_eq _ (Set.mem_Ici.2 le_rfl)] at ha'
    exact key a ha'.1 ha'.2
  · change run.width (((run.into (run.region ((frame ∅).server i) ((frame ∅).span j))).filter
      fun g => run.x g ∉ (frame ∅).server i) ∩ _) ≤ 1
    refine (width_mono run inter_subset_left).trans ?_
    rw [window_eq]
    change run.width ((run.into {3}).filter fun g => run.x g ∉ ({true} : Finset Bool)) ≤ 1
    decide

/-- The fit bound at the one bit a covered window can read where a server carries nothing or its link nothing. -/
theorem covered_one (c m β : ℕ) (h : m + min β 1 = 1) :
    fitted.Valid ((frame ∅).unaccounted (hw c m β) 0 0 1 apart : ℕ) ∧
      fitted.bound ((frame ∅).n * (frame ∅).cuts.J) ((frame ∅).unaccounted (hw c m β) 0 0 1 apart : ℕ) ≤ 1 / 4 := by
  have hu : (frame ∅).unaccounted (hw c m β) 0 0 1 apart = 1 := by
    simpa [Frame.unaccounted, m_eq, b_eq, ω_eq] using h
  have hk : (frame ∅).n * (frame ∅).cuts.J = 1 := rfl
  refine ⟨⟨by norm_num, by norm_num, Nat.cast_nonneg _, ?_⟩, ?_⟩
  · rw [hu]
    norm_num
  · rw [fit_bound, hu, hk]
    norm_num

end Slowdown.SecurityProofs.SecureWitness

namespace Slowdown.SecurityProofs

open Finset Slowdown.Security Slowdown.Security.Witness SecureWitness

theorem WorkBounded_honest : Guarantees.WorkBounded_honest :=
  ⟨fun _ => Set.mem_univ _, rfl, by rw [work_one]; norm_num, (served_mem univ).1.2.1,
    fun i j => ((served_mem univ).2 i j).2 (mem_univ _), served_shares⟩

theorem WorkBounded_nontrivial : Guarantees.WorkBounded_nontrivial := by
  have hY : ((frame univ).unaccountedWork (hw 0 1 1) univ (fun _ _ => 0) apart : ℝ) ≤ 0 := by
    rw [work_one]; norm_num
  have hB : trained ∈ Prohibited (frame univ) fitted 0 := ⟨apart, trained_prohibited univ (by norm_num)⟩
  exact ⟨fun _ => Set.mem_univ _, rfl, hY, fun _ _ => Nat.zero_le _, trained_shares univ,
    fun hW => WorkBounded (frame univ) (fun _ _ => 0) (hw 0 1 1) fitted apart 0 (fun _ => Set.mem_univ _) rfl hY
      trained hW (fun _ _ => Nat.zero_le _) (trained_shares univ) hB, hB⟩

theorem WorkBounded_nontrivial_accounted : Guarantees.WorkBounded_nontrivial_accounted := by
  have hY : ((frame univ).unaccountedWork (hw 1 1 1) univ (fun _ _ => 1) apart : ℝ) ≤ 0 := by
    rw [work_one]; norm_num
  have hB : trained ∈ Prohibited (frame univ) fitted 0 := ⟨apart, trained_prohibited univ (by norm_num)⟩
  exact ⟨fun _ => Set.mem_univ _, rfl, hY, feasible.2.1, trained_shares univ,
    fun hA => WorkBounded (frame univ) (fun _ _ => 1) (hw 1 1 1) fitted apart 0 (fun _ => Set.mem_univ _) rfl hY
      trained feasible.2.1 hA (trained_shares univ) hB, hB⟩

theorem WorkBounded_nontrivial_shared : Guarantees.WorkBounded_nontrivial_shared := by
  have hY : ((frame univ).unaccountedWork (hw 1 1 1) univ (fun _ _ => 1) apart : ℝ) ≤ 0 := by
    rw [work_one]; norm_num
  have hA : ∀ i j, served ∈ WorkAtLeast (frame univ) i j 1 := fun i j => ((served_mem univ).2 i j).2 (mem_univ _)
  exact ⟨fun _ => Set.mem_univ _, rfl, hY, (served_mem univ).1.2.1, hA,
    fun hS => WorkBounded (frame univ) (fun _ _ => 1) (hw 1 1 1) fitted apart 0 (fun _ => Set.mem_univ _) rfl hY
      served (served_mem univ).1.2.1 hA hS served_prohibited, served_prohibited⟩

theorem WorkBounded_nontrivial_bound : Guarantees.WorkBounded_nontrivial_bound :=
  ⟨fun _ => Set.mem_univ _, rfl, (served_mem univ).1.2.1, fun i j => ((served_mem univ).2 i j).2 (mem_univ _),
    served_shares, by rw [work_one]; norm_num, served_prohibited⟩

theorem MemoryBounded_honest : Guarantees.MemoryBounded_honest := by
  have hu : (frame ∅).unaccounted (hw 1 1 1) 1 1 1 carried = 2 := by
    simp [Frame.unaccounted, m_eq, b_eq, ω_eq]
  have hk : (frame ∅).n * (frame ∅).cuts.J = 1 := rfl
  refine ⟨fun _ => Set.mem_univ _, fit_holds _, rfl, ⟨by norm_num, by norm_num, Nat.cast_nonneg _, ?_⟩, ?_,
    (served_mem ∅).1.1, (served_mem ∅).1.2.2.1, (served_mem ∅).1.2.2.2,
    fun i j => ((served_mem ∅).2 i j).1 (notMem_empty _), served_shares_covered _⟩
  · rw [hu]
    norm_num
  · rw [fit_bound, hu, hk]
    norm_num

theorem MemoryBounded_nontrivial : Guarantees.MemoryBounded_nontrivial := by
  obtain ⟨hV, hY⟩ := covered_one 1 0 1 rfl
  have hA : ∀ i j, trained ∈ HeldAtLeast (frame ∅) i j 0 ∧ trained ∈ DeliveredAtLeast (frame ∅) i j 0 ∧
      trained ∈ DeliveredAtMost (frame ∅) i j 1 := fun i j => (accounted_covered i j).1 (notMem_empty _)
  have hB : trained ∈ Prohibited (frame ∅) fitted (1 / 4) := ⟨apart, trained_prohibited ∅ (by norm_num)⟩
  exact ⟨fun _ => Set.mem_univ _, fit_holds recipe, rfl, hV, hY, order, bandwidth 1 le_rfl, hA, trained_shares ∅,
    fun hM => MemoryBounded (frame ∅) 0 0 1 (hw 1 0 1) fitted apart (1 / 4) (fun _ => Set.mem_univ _)
      (fit_holds recipe) rfl hV hY trained order hM (bandwidth 1 le_rfl) hA (trained_shares ∅) hB, hB⟩

theorem MemoryBounded_nontrivial_delivered : Guarantees.MemoryBounded_nontrivial_delivered := by
  obtain ⟨hV, hY⟩ := covered_one 1 1 0 rfl
  have hA : ∀ i j, trained ∈ HeldAtLeast (frame ∅) i j 0 ∧ trained ∈ DeliveredAtLeast (frame ∅) i j 0 ∧
      trained ∈ DeliveredAtMost (frame ∅) i j 1 := fun i j => (accounted_covered i j).1 (notMem_empty _)
  have hB : trained ∈ Prohibited (frame ∅) fitted (1 / 4) := ⟨apart, trained_prohibited ∅ (by norm_num)⟩
  have hM : trained ∈ HeldWithin (hw 1 1 0) := fun X _ t => memory 1 le_rfl X t
  exact ⟨fun _ => Set.mem_univ _, fit_holds recipe, rfl, hV, hY, order, hM, hA, trained_shares ∅,
    fun hL => MemoryBounded (frame ∅) 0 0 1 (hw 1 1 0) fitted apart (1 / 4) (fun _ => Set.mem_univ _)
      (fit_holds recipe) rfl hV hY trained order hM hL hA (trained_shares ∅) hB, hB⟩

end Slowdown.SecurityProofs
