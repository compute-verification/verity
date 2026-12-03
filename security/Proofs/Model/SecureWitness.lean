module

public import Proofs.Model.Secure
public import Proofs.Slowdown.SecureWitness

/-!
# `WorkBounded`'s premises hold together, and each is needed

At the run of `Definitions.Model.Witness` with its one window missed. With every gate the declared circuit's
(`served`), the declared circuit does all the server's work and a reference training algorithm shares its one counted
multiplication with it (`within`), so the count is `1`. With one premise dropped the run is prohibited at the count:
the compute rate (`trained` on a server that does no work), the amount of work (`trained` at work that accounts for
everything), what is shared (`served` at nothing shared) and the count (`served` at the count `0`).
-/

@[expose] public section

open InferenceOnly

namespace Slowdown.SecurityProofs.SecureWitness

open Verity ResourceAccounting ResourceAccounting.SecurityProofs.Actual Finset Slowdown.Security
  Slowdown.Security.Witness

/-- What is shared when the reference training algorithm's one counted multiplication is the declared circuit's. -/
abbrev within : Shared := ⟨0, 0, 1⟩

/-- A reference training algorithm shares nothing with a declared circuit of no gate. -/
theorem trained_shares (I : Finset (Fin (1 * cuts.J))) : trained ∈ SharesAtMost (frame I) fitted apart := by
  classical
  intro sh' c emb T start hT
  exact ⟨hT.load, hT.prem,
    fun i j _ => by simp [Computation.carries, Placed.stateIn, Circuit.width],
    fun i j _ => by simp [Computation.reads, Circuit.width],
    fun i j _ => Nat.le_of_eq (card_eq_zero.2 (eq_empty_of_forall_notMem fun g hg =>
      notMem_empty _ (mem_inter.1 (mem_filter.1 hg).2).2))⟩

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

end Slowdown.SecurityProofs
