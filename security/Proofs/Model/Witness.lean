module

public import Definitions.Model.Witness
public import Definitions.Model.Amounts
public import Proofs.ResourceAccounting.Actual.Outside

/-!
# The model's witness run

The run of `Definitions.Model.Witness`: four one-bit gates, one server of one leaf joined to the world outside by
one link, over one tick and one window. The hardware's three limits are parameters (`hw c m β`), and at limits per
leaf the feasible set is four clauses, each a statement about a leaf or the link (`feasible_iff`). The run is
feasible at one unit of work a tick, one bit of memory and one bit a tick of link (`feasible`), and with every gate
the declared circuit's, the declared gates do the server's one unit of work, hold its one bit and are delivered its
link's one (`served_work`, `served_held`, `delivered_univ`).
-/

@[expose] public section

open InferenceOnly

namespace Verity.SecurityProofs.Witness

open Verity ResourceAccounting ResourceAccounting.SecurityProofs.Actual Finset Verity.Security
  Verity.Security.Witness

variable (c m β : ℕ)

theorem region_empty (X : Finset Bool) {I : Set ℕ} (h : 0 ∉ I) : run.region X I = ∅ := by
  ext g
  simp [mem_region run, h]

theorem region_eq (X : Finset Bool) {I : Set ℕ} (h : 0 ∈ I) :
    run.region X I = univ.filter fun g : Fin 4 => 2 ≤ g.val ∧ run.x g ∈ X := by
  ext g
  simp only [mem_region run, h, and_true, mem_filter, mem_univ, true_and]
  exact and_congr_left fun _ => by simp; omega

/-- The order clause: a gate reads only gates at its tick or before. -/
def Order (M : Computation Bool Unit) : Prop := M.run.A.Causal fun _ _ => 0

/-- The work clause: a leaf does at most `c` units of work a tick. -/
def Work (M : Computation Bool Unit) : Prop :=
  ∀ p a b, M.run.A.work M.usage.π (M.run.A.region {p} (Set.Ico a b)) ≤ c * (b - a)

/-- The memory clause: at each tick a set of leaves holds, with what is in flight between them, at most `m` bits a
leaf. -/
def Memory (M : Computation Bool Unit) : Prop := ∀ X t, M.run.mem X t ≤ ∑ _p ∈ X, m

/-- The bandwidth clause: each way the link carries at most `β` bits a tick. -/
def Bandwidth (M : Computation Bool Unit) : Prop :=
  ∀ y a b, M.run.A.width (M.run.A.readOn M.usage.link () y (Set.Ico a b)) ≤ β * (b - a)

/-- The feasible set at the hardware `hw c m β` is the four clauses. -/
theorem feasible_iff (M : Computation Bool Unit) :
    M ∈ H (hw c m β) ↔ Order M ∧ Work c M ∧ Memory m M ∧ Bandwidth β M := by
  constructor
  · rintro ⟨ho, hw, hm, hl⟩
    refine ⟨ho, fun p a b => ?_, fun X t => hm X (Set.mem_univ _) t, fun y a b => hl.2 () y a b⟩
    have h := hw {p} (Set.mem_univ _) a b
    simpa [Hardware.ofLeaves] using h
  · rintro ⟨ho, hw, hm, hl⟩
    refine ⟨ho, computeRate_of_leaves M.run.A hw, fun X _ t => hm X t, fun g a _ hne => ?_, fun _ y a b => hl y a b⟩
    change (false, true) = (M.run.A.x a, M.run.A.x g) ∨ (false, true) = (M.run.A.x g, M.run.A.x a)
    cases hxa : M.run.A.x a <;> cases hxg : M.run.A.x g <;> simp_all

theorem order : Order trained := fun _ _ _ => le_rfl

theorem work (hc : 1 ≤ c) : Work c trained := by
  intro p a b
  change run.work usage.π (run.region {p} (Set.Ico a b)) ≤ c * (b - a)
  by_cases h : (0 : ℕ) ∈ Set.Ico a b
  · rw [region_eq _ h]
    have h1 : ∀ p : Bool,
        run.work usage.π (univ.filter fun g : Fin 4 => 2 ≤ g.val ∧ run.x g ∈ ({p} : Finset Bool)) ≤ 1 := by
      decide
    have hab : 1 ≤ b - a := by
      have := h.1
      have := h.2
      omega
    exact (h1 p).trans (Nat.mul_pos hc hab)
  · rw [region_empty _ h]
    simp [Placed.work]

theorem memory (hm : 1 ≤ m) : Memory m trained := by
  intro X t
  change actual.mem X t ≤ ∑ _p ∈ X, m
  have key : ∀ X : Finset Bool, run.width (univ.filter fun a => run.isInput a = true ∧ run.x a ∈ X) ≤ ∑ _p ∈ X, 1 := by
    decide
  refine ((width_mono run fun a ha => ?_).trans (key X)).trans (sum_le_sum fun _ _ => hm)
  simp only [Actual.Run.state, mem_filter, mem_univ, true_and] at ha
  refine mem_filter.2 ⟨mem_univ a, ?_⟩
  rcases ha with ⟨y, hy, ha⟩ | ⟨ha, hx⟩
  · obtain ⟨hi, hxa⟩ := ha
    subst hxa
    exact ⟨hi, hy⟩
  · obtain ⟨hna, g, hg, -⟩ := (ResourceAccounting.SecurityProofs.Actual.mem_into run).1 ha
    have ht : (0 : ℕ) ∈ Set.Ici t := ((mem_region run).1 hg).2.2
    refine ⟨?_, hx⟩
    by_contra hi
    exact hna ((mem_region run).2 ⟨by simpa using hi, hx, ht⟩)

theorem bandwidth (hβ : 1 ≤ β) : Bandwidth β trained := by
  intro y a b
  change run.width (run.readOn usage.link () y (Set.Ico a b)) ≤ β * (b - a)
  by_cases h : (0 : ℕ) ∈ Set.Ico a b
  · have key : ∀ g k : Fin 4, g ∈ run.reads k → run.x g ≠ run.x k → g ∈ ({2} : Finset (Fin 4)) := by decide
    have hsub : run.readOn usage.link () y (Set.Ico a b) ⊆ {2} := by
      intro g hg
      simp only [Placed.readOn, mem_filter, mem_univ, true_and] at hg
      obtain ⟨k, hk, hx, -⟩ := hg
      exact key g k hk hx
    have hab : 1 ≤ b - a := by
      have := h.1
      have := h.2
      omega
    exact (width_mono run hsub).trans ((show run.width {2} ≤ 1 by decide).trans (Nat.mul_pos hβ hab))
  · have he : run.readOn usage.link () y (Set.Ico a b) = ∅ := by
      ext g
      simp [Placed.readOn, h]
    rw [he]
    simp [Circuit.width]

theorem feasible : trained ∈ H (hw 1 1 1) :=
  (feasible_iff 1 1 1 trained).2 ⟨order, work 1 le_rfl, memory 1 le_rfl, bandwidth 1 le_rfl⟩

theorem window_eq (i : Fin frame.n) (j : Fin frame.cuts.J) :
    run.region (frame.server i) (frame.span j) = {3} := by
  have hj : j = (0 : Fin 1) := Subsingleton.elim _ _
  subst hj
  change run.region {true} (Set.Ico 0 1) = {3}
  rw [region_eq _ (show (0 : ℕ) ∈ Set.Ico 0 1 from ⟨le_rfl, Nat.one_pos⟩)]
  decide

/-- The link delivers one bit to the server in the window. -/
theorem delivered_univ (i : Fin frame.n) (j : Fin frame.cuts.J) :
    ∑ t ∈ Finset.Ico (frame.cuts.τ j.castSucc) (frame.cuts.τ j.succ),
      run.width (((run.into (run.region (frame.server i) (Set.Ico t (t + 1)))).filter
        fun g => run.x g ∉ frame.server i) ∩ univ) = 1 := by
  have hj : j = (0 : Fin 1) := Subsingleton.elim _ _
  subst hj
  change ∑ t ∈ Finset.Ico 0 1, run.width (((run.into (run.region {true} (Set.Ico t (t + 1)))).filter
    fun g => run.x g ∉ ({true} : Finset Bool)) ∩ univ) = 1
  rw [show Finset.Ico 0 1 = {0} from rfl, sum_singleton,
    region_eq _ (show (0 : ℕ) ∈ Set.Ico 0 (0 + 1) from ⟨le_rfl, Nat.one_pos⟩)]
  decide

/-- The run with every gate the declared circuit's is feasible. -/
theorem served_feasible : served ∈ H (hw 1 1 1) := feasible

/-- Its declared gates do the one unit of work the server does. -/
theorem served_work (i : Fin frame.n) (j : Fin frame.cuts.J) : served ∈ WorkAtLeast frame i j 1 := by
  have hj : j = (0 : Fin 1) := Subsingleton.elim _ _
  subst hj
  change 1 ≤ run.work usage.π (run.region (frame.server i) (frame.span 0) ∩ univ)
  rw [window_eq]
  decide

/-- They hold the one bit the server carries. -/
theorem served_held (i : Fin frame.n) (j : Fin frame.cuts.J) : served ∈ HeldAtLeast frame i j 1 := by
  have hj : j = (0 : Fin 1) := Subsingleton.elim _ _
  subst hj
  change 1 ≤ run.width (actual.state {true} 0 ∩ univ)
  have h0 : (0 : Fin run.N) ∈ actual.state {true} 0 ∩ univ := by
    simp only [Actual.Run.state, mem_inter, mem_filter, mem_univ, true_and, and_true]
    exact Or.inl ⟨true, mem_singleton_self _, by decide, by decide⟩
  exact (by decide : 1 ≤ run.w 0).trans (single_le_sum (f := fun a => run.w a) (fun _ _ => Nat.zero_le _) h0)

end Verity.SecurityProofs.Witness
