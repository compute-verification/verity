module

public import Proofs.Constructions.Flock.Numbers
public import Proofs.Constructions.Flock.Masked.Play
public import Proofs.Constructions.Flock.Masked.Collisions

/-!
# Error bounds for masked Flock

* Masked Flock at `m = 25`, at Flock ZK's parameters (`TabZK.M1`, which setup's accept gives): the knowledge error is at
  most `2^-203 + κ + 17864·√κ + 2^(13+b)·κ + 2^-b` at `2^(13+b)` reruns (`Masked.knowledgeError_le_25`), and so are both
  masked headlines' errors on Core's execution (`Masked.sound_of_masked_setting_play_25`,
  `Masked.knowledge_sound_of_masked_setting_play_25`).
-/

@[expose] public section

namespace FlockArgument

open FlockSoundness FlockSoundness.Model FlockSoundness.Accounting FlockSoundness.Discharge.Exec Verity Verity.Game

variable {F K : Type} [Field F] [Fintype F] [DecidableEq F] [Field K] [Fintype K] [DecidableEq K]
variable {D Sl : Type} [Inhabited D] [Inhabited Sl]

namespace Masked

open Verity.Flock.Argument FlockSoundness.Refine FlockSoundness.Discharge FlockSoundness.Discharge.ZkSession
open FlockSoundness.Discharge.ZkLink FlockSoundness.Discharge.ZkHidden FlockSoundness.Discharge.ZkExec
open _root_.Flock (Stmt)
open Rounds (Message)

variable {mPts : ℕ}

/-- **`κ` bounds the collision probability of every finder `Masked.knowledgeError_le_found` names** at the prover
`σ`. The finders' hash budgets are not modelled. -/
structure FindersBelow (A : Arith F K) (Hs : Hashes F D Sl) (T : TabZK F mPts) (σ : Strategy (maskedTable A Hs T))
    (κ : ℝ) : Prop where
  level0 : found Hs.H (adv₀SFinderZ A Hs T [] [] (σ.1 0) σ.2) ≤ κ
  self : found Hs.H (selfSFinderZ A Hs T [] [] (σ.1 0) σ.2) ≤ κ
  levels : ∀ r ℓ, found Hs.H (advRSFinderZ A Hs T [] [] (σ.1 0) r ℓ σ.2) ≤ κ
  pads : ∀ r, found Hs.H (advPadsSFinderZ A Hs T [] [] (σ.1 0) r σ.2) ≤ κ
  tau : ∀ r, found Hs.H (advTauSFinderZ A Hs T [] [] (σ.1 0) r σ.2) ≤ κ

omit [DecidableEq F] in
theorem m1Schedule_m (w : Bool) {m : ℕ} (h1 : 25 ≤ m) (h2 : m ≤ 35) : (m1Schedule w m).m = m := by
  interval_cases m <;> cases w <;> decide

/-- **The masked knowledge error at `m = 25` and `2^(13+b)` reruns**, at Flock ZK's parameters and under `κ`: at most
`2^-203 + κ + 17864·√κ + 2^(13+b)·κ + 2^-b`. -/
theorem knowledgeError_le_25 (A : Arith F K) (Hs : Hashes F D Sl) (T : TabZK F mPts)
    (hF : Fintype.card F = 2 ^ 128) (hT : T.M1) (h25 : T.S.m = 25) {σ : Strategy (maskedTable A Hs T)} {κ : ℝ}
    (h : FindersBelow A Hs T σ κ) (b : ℕ) :
    knowledgeError A Hs T (2 ^ (13 + b)) σ ≤
      (2 : ℝ) ^ (-(203 : ℝ)) + κ + 17864 * Real.sqrt κ + (2 ^ (13 + b) * κ + (1 / 2) ^ b) := by
  have hB := ENNReal.toReal_le_of_le_ofReal (by positivity) (T.bound_le_m1 hF hT)
  obtain ⟨w, m, h1, h2, hsch, -, -, -, hN, -, -⟩ := hT
  obtain rfl : m = 25 := by rw [← m1Schedule_m w h1 h2, ← hsch, T.hmsch, h25]
  have hL : Levels25 T.sch ∧ (lvOf T.sch 0).logLen = 13 := by
    rw [hsch]
    unfold Levels25
    cases w <;> decide
  have hr := mul_le_mul_of_nonneg_left (show 2 * rewindSum T.sch ≤ 1478 by linarith [rewindSum_25 hL.1])
    (Real.sqrt_nonneg κ)
  have hR := rewinding_le_kappa T.sch _ h.levels
  have hN' : (T.N : ℝ) ≤ 2 ^ 13 := by exact_mod_cast hN
  have hP : ∑ r ∈ Finset.range 2, Real.sqrt (T.N * T.N * found Hs.H (advPadsSFinderZ A Hs T [] [] (σ.1 0) r σ.2)) ≤
      2 ^ 14 * Real.sqrt κ := by
    refine (Finset.sum_le_sum fun r _ => (Real.sqrt_le_sqrt (mul_le_mul_of_nonneg_left (h.pads r)
      (by positivity))).trans_eq (Real.sqrt_mul (by positivity) κ)).trans ?_
    rw [Real.sqrt_mul_self (by positivity)]
    simp only [Finset.sum_const, Finset.card_range, nsmul_eq_mul, Nat.cast_ofNat]
    nlinarith [Real.sqrt_nonneg κ]
  have hτ : ∑ r ∈ Finset.range 2, Real.sqrt (found Hs.H (advTauSFinderZ A Hs T [] [] (σ.1 0) r σ.2)) ≤
      2 * Real.sqrt κ := by
    refine (Finset.sum_le_sum fun r _ => Real.sqrt_le_sqrt (h.tau r)).trans_eq ?_
    simp
  have he : (2 : ℝ) ^ 13 / (Real.exp 1 * 2 ^ (13 + b)) ≤ (1 / 2) ^ b := by
    rw [div_le_iff₀ (by positivity), pow_add, one_div, inv_pow]
    have : (1 : ℝ) ≤ Real.exp 1 := Real.one_le_exp (by norm_num)
    calc (2 : ℝ) ^ 13 = (2 ^ b)⁻¹ * (1 * (2 ^ 13 * 2 ^ b)) := by field_simp
      _ ≤ (2 ^ b)⁻¹ * (Real.exp 1 * (2 ^ 13 * 2 ^ b)) := by gcongr
  have hk := knowledgeError_le_found A Hs T (2 ^ (13 + b)) σ
  rw [hL.2] at hk
  push_cast at hk
  refine hk.trans ((add_le_add (add_le_add (add_le_add (add_le_add (add_le_add hB (hR.trans hr)) hP) hτ) h.self)
    (add_le_add (mul_le_mul_of_nonneg_left h.level0 (by positivity)) he)).trans_eq ?_)
  ring

variable {n : ℕ} {p : Verity.Flock.Plain.Profile} {sample : Lean.Json} {bound : ℕ} {s : Setting}

/-- **`knowledge_sound_of_masked_setting_play` at `m = 25` and `2^(13+b)` reruns, as a number**: the bound
`2^-203 + κ + 17864·√κ + 2^(13+b)·κ + 2^-b`, for every bound `κ` on the collision probability of the named finders at
`strategyZk`. -/
theorem knowledge_sound_of_masked_setting_play_25 (h : Verity.Flock.Masked.setting p sample bound = .ok s)
    (hT : FlockTags s.profile.files.tags) (hc : s.profile.files.count ≤ 1) (hgood : Claims.Json.Good s.sample) :
    ∃ t, ∃ hsu : Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t),
      ∃ y : SampleSetupZKH (Plan.zkIn s) s.spec.mPts (∅ : Finset (Fin n)) (_root_.Flock.norm s.sample),
        ∃ hy : y.x.st = t, MaskSlot t ∧ y.table.M1 ∧ ∃ hS : (∃ hwf : StmtWF t, y.table.S = stmtOf t hwf (regionsOf t)),
          ∀ (tb : Table) (l : Security.Ports tb.circuit.Gate 1024), table t = .ok tb → tb.ports = .ok l → t.m = 25 →
            ∀ b : ℕ, RerunKnowledgeWithin (playAtWith Verity.Flock.Masked.ops s) (fun run => run.1 () = some [true])
              ((tb.statement l).Holds Op.eval) (2 ^ (13 + b)) fun Pv first bounded => ∀ κ : ℝ,
                FindersBelow execArith hs512 y.table
                  (strategyZk h hT hc hgood hsu y hy hS (numbered (remembered s.schedule.turns (Pv first))) first) κ →
                bounded ((2 : ℝ) ^ (-(203 : ℝ)) + κ + 17864 * Real.sqrt κ + (2 ^ (13 + b) * κ + (1 / 2) ^ b)) := by
  obtain ⟨t, hs, y, hy, hM, hM1, hS, know⟩ := knowledge_sound_of_masked_setting_play (n := n) h hT hc hgood
  refine ⟨t, hs, y, hy, hM, hM1, hS, fun tb l htab hl h25 b => ?_⟩
  obtain ⟨Ex, hEx, bounded⟩ := know tb l htab hl (2 ^ (13 + b)) Nat.one_le_two_pow
  obtain ⟨_, e⟩ := hS
  exact ⟨Ex, hEx, fun Pv x κ hκ c₀ s₀ => (bounded Pv x c₀ s₀).trans
    (knowledgeError_le_25 execArith hs512 y.table FlockLevel3.card_F hM1 (by rw [e]; exact h25) hκ b)⟩

/-- **`sound_of_masked_setting_play` at `m = 25`, as a number**: on a statement with no witness, Core's masked
execution against any prover returns the verdict one with probability at most
`2^-203 + κ + 17864·√κ + 2^(13+b)·κ + 2^-b` at every `b`, for every bound `κ` on the collision probability of the named
finders at `strategyZk`. -/
theorem sound_of_masked_setting_play_25 (h : Verity.Flock.Masked.setting p sample bound = .ok s)
    (hT : FlockTags s.profile.files.tags) (hc : s.profile.files.count ≤ 1) (hgood : Claims.Json.Good s.sample) :
    ∃ t, ∃ hsu : Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t),
      ∃ y : SampleSetupZKH (Plan.zkIn s) s.spec.mPts (∅ : Finset (Fin n)) (_root_.Flock.norm s.sample),
        ∃ hy : y.x.st = t, MaskSlot t ∧ y.table.M1 ∧ ∃ hS : (∃ hwf : StmtWF t, y.table.S = stmtOf t hwf (regionsOf t)),
          ∀ (tb : Table) (l : Security.Ports tb.circuit.Gate 1024), table t = .ok tb → tb.ports = .ok l → t.m = 25 →
            ∀ (σ : Rounds.Execution.Strategy) (first : Message), (¬∃ wit, (tb.statement l).Holds Op.eval wit) →
              ∀ (b : ℕ) (κ : ℝ), FindersBelow execArith hs512 y.table
                (strategyZk h hT hc hgood hsu y hy hS (numbered (remembered s.schedule.turns σ)) first) κ →
              Claims.Pr (fun ω : Live s => (playAtWith Verity.Flock.Masked.ops s first σ ω).1 () = some [true]) ≤
                (2 : ℝ) ^ (-(203 : ℝ)) + κ + 17864 * Real.sqrt κ + (2 ^ (13 + b) * κ + (1 / 2) ^ b) := by
  obtain ⟨t, hs, y, hy, hM, hM1, hS, know⟩ := knowledge_sound_of_masked_setting_play_25 (n := n) h hT hc hgood
  exact ⟨t, hs, y, hy, hM, hM1, hS, fun tb l htab hl h25 σ first hno b κ hκ =>
    (know tb l htab hl h25 b).sound hno σ first κ hκ⟩

end Masked

end FlockArgument
