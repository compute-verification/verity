module

public import Proofs.Constructions.Chance
public import Proofs.Constructions.Flock.Play
public import Proofs.Constructions.Flock.Spot.Chain
public import Proofs.Constructions.Flock.Table.Collisions
public import Proofs.Constructions.Flock.Table.Numbers

/-!
# The headlines' errors as numbers

* Any table: `soundError` and `epsMinus` under one bound `κ` on the collision probability of every
  finder `soundError_le_found` names (`FindersBelow`) are the oracle term, `κ`, and `√κ` times a coefficient
  of the schedule alone (`soundError_le_kappa`, `epsMinus_le_kappa`).
* At `m = 25` and a shape in range: `2^-205 + κ + 3368·√κ`, and at `2^(13+b)` reruns
  `2^-205 + κ + 1478·√κ + 2^(13+b)·κ + 2^-b` (`soundError_le_of_25`, `knowledgeError_le_25`).
* On Core's execution, the two headlines with those numbers (`sound_of_setting_play_25`,
  `knowledge_sound_of_setting_play_25`), under `At25` of the statement the setup returns, a decidable condition on its
  `m`, its circuit's `kLog`, its number of regions and its `mPts`. That `m = 25` is not a consequence of `PlanAgrees`,
  which holds at other sizes too.
* `Instance.error_le_25`: the knowledge error at an instance, for every prover, which is the bound `e` of `spot_flock`.
-/

@[expose] public section

namespace FlockArgument

open FlockSoundness FlockSoundness.Model FlockSoundness.Accounting FlockSoundness.Discharge.Exec Verity Verity.Game

variable {F K : Type} [Field F] [Fintype F] [DecidableEq F] [Field K] [Fintype K] [DecidableEq K]
variable {D Sl : Type} [Inhabited D] [Inhabited Sl] {A : Arith F K}

/-- The rewinding coefficient of a schedule: `√(2^logLen·Q)` summed over its levels after the first. -/
noncomputable def rewindSum (sch : Schedule) : ℝ :=
  ∑ ℓ ∈ Finset.Icc 1 sch.levels.length, Real.sqrt (2 ^ (lvOf sch ℓ).logLen * (lvOf sch ℓ).queries)

/-- **`κ` bounds the collision probability of every finder `soundError_le_found` names** at the prover `σ`:
level 0's, the self-clash's, and every repetition and level's. The finders' hash budgets are not modelled. -/
structure FlockTable.FindersBelow (I : FlockTable A) (H : List UInt8 → D) (E : Merkle.Enc (List F) D)
    (Lf : Merkle.Leaf (List F) Sl D H) (σ : Strategy (I.game H E Lf)) (κ : ℝ) : Prop where
  level0 : found H (adv₀FinderL A H E Lf I.S I.sch I.hm I.ptLocal I.mPts σ) ≤ κ
  self : found H (selfFinderL A H E Lf I.S I.sch I.hm I.ptLocal I.mPts σ) ≤ κ
  levels : ∀ r ℓ,
    found H (advRFinderL A H E Lf I.S I.m I.k0 I.l₀ I.l₁ I.rest I.ext I.hk0 I.hm I.ptLocal I.mPts r ℓ σ) ≤ κ

variable (H : List UInt8 → D) (E : Merkle.Enc (List F) D) (Lf : Merkle.Leaf (List F) Sl D H) (I : FlockTable A)
  (σ : Strategy (I.game H E Lf)) {κ : ℝ}

omit [Fintype F] [DecidableEq F] [Fintype K] [DecidableEq K] [Inhabited D] [Inhabited Sl] in
/-- The rewinding terms of every repetition and level of a schedule, each prover term at most `κ`, are at most
`√κ·2·rewindSum`. -/
theorem rewinding_le_kappa (sch : Schedule) (f : ℕ → ℕ → ℝ) (h : ∀ r ℓ, f r ℓ ≤ κ) :
    ∑ r ∈ Finset.range 2, ∑ ℓ ∈ Finset.Icc 1 sch.levels.length,
        Real.sqrt (2 ^ (lvOf sch ℓ).logLen * (lvOf sch ℓ).queries * f r ℓ) ≤ Real.sqrt κ * (2 * rewindSum sch) := by
  have step (r : ℕ) : ∑ ℓ ∈ Finset.Icc 1 sch.levels.length,
      Real.sqrt (2 ^ (lvOf sch ℓ).logLen * (lvOf sch ℓ).queries * f r ℓ) ≤ Real.sqrt κ * rewindSum sch := by
    rw [rewindSum, Finset.mul_sum]
    refine Finset.sum_le_sum fun ℓ _ => ?_
    rw [mul_comm (Real.sqrt κ), ← Real.sqrt_mul (by positivity)]
    exact Real.sqrt_le_sqrt (mul_le_mul_of_nonneg_left (h r ℓ) (by positivity))
  refine (Finset.sum_le_sum fun r _ => step r).trans (le_of_eq ?_)
  simp
  ring

/-- `ε_c⁻` under `κ`: at most the oracle term, plus `κ`, plus `√κ·2·rewindSum`. -/
theorem epsMinus_le_kappa (h : I.FindersBelow H E Lf σ κ) :
    I.epsMinus H E Lf σ ≤ tableError I.sch (I.S.shape I.mPts) + κ + Real.sqrt κ * (2 * rewindSum I.sch) :=
  (add_le_add (add_le_add le_rfl ((rewinding_le_found H E Lf I σ).trans (rewinding_le_kappa I.sch _ h.levels)))
    ((selfClash_le_found A H E Lf I.S _ I.hm I.ptLocal I.mPts σ).trans h.self)).trans_eq (add_right_comm _ _ _)

/-- **The soundness error under `κ`**: at most the oracle term, plus `κ`, plus `√κ` times
`2·rewindSum + √(2^(logLen₀+1)·Q₀)`. -/
theorem soundError_le_kappa (h : I.FindersBelow H E Lf σ κ) :
    I.soundError H E Lf σ ≤
      tableError I.sch (I.S.shape I.mPts) + κ +
        Real.sqrt κ * (2 * rewindSum I.sch + Real.sqrt (2 ^ (I.l₀.logLen + 1) * I.l₀.queries)) := by
  have h0 : Real.sqrt (2 ^ I.l₀.logLen * (2 * I.l₀.queries) *
      found H (adv₀FinderL A H E Lf I.S I.sch I.hm I.ptLocal I.mPts σ)) ≤
      Real.sqrt κ * Real.sqrt (2 ^ (I.l₀.logLen + 1) * I.l₀.queries) := by
    rw [mul_comm (Real.sqrt κ), ← Real.sqrt_mul (by positivity)]
    have := mul_le_mul_of_nonneg_left h.level0 (show (0 : ℝ) ≤ 2 ^ I.l₀.logLen * (2 * I.l₀.queries) by positivity)
    exact Real.sqrt_le_sqrt (this.trans_eq (by ring))
  have := soundError_le_found H E Lf I σ
  have := rewinding_le_kappa I.sch _ h.levels
  have := h.self
  linarith

/-! ## At `m = 25` -/

/-- The levels after the first at `m = 25`: `2^11`, `2^9`, `2^7` symbols and `106`, `71`, `53` queries, and no fifth. -/
def Levels25 (sch : Schedule) : Prop :=
  sch.levels.length = 4 ∧ (lvOf sch 1).logLen = 11 ∧ (lvOf sch 1).queries = 106 ∧ (lvOf sch 2).logLen = 9 ∧
    (lvOf sch 2).queries = 71 ∧ (lvOf sch 3).logLen = 7 ∧ (lvOf sch 3).queries = 53 ∧ (lvOf sch 4).queries = 0

theorem levels25_fast100 {sch : Schedule} (h : fast100 25 = some sch) : Levels25 sch := by
  obtain rfl : Accounting.mk 25 6 [12, 9, 6, 3] 3 = sch := Option.some.inj h
  unfold Levels25
  decide

/-- **The rewinding coefficient at `m = 25`** is at most `738.98`. -/
theorem rewindSum_25 {sch : Schedule} (h : Levels25 sch) : rewindSum sch ≤ 73898 / 100 := by
  obtain ⟨hlen, l1, q1, l2, q2, l3, q3, q4⟩ := h
  rw [rewindSum, hlen, show Finset.Icc 1 4 = ({1, 2, 3, 4} : Finset ℕ) by decide, Finset.sum_insert (by decide),
    Finset.sum_insert (by decide), Finset.sum_insert (by decide), Finset.sum_singleton, l1, q1, l2, q2, l3, q3, q4]
  have a1 : Real.sqrt (2 ^ 11 * ((106 : ℕ) : ℝ)) ≤ 46594 / 100 := Real.sqrt_le_iff.2 ⟨by norm_num, by norm_num⟩
  have a2 : Real.sqrt (2 ^ 9 * ((71 : ℕ) : ℝ)) ≤ 19067 / 100 := Real.sqrt_le_iff.2 ⟨by norm_num, by norm_num⟩
  have a3 : Real.sqrt (2 ^ 7 * ((53 : ℕ) : ℝ)) ≤ 8237 / 100 := Real.sqrt_le_iff.2 ⟨by norm_num, by norm_num⟩
  rw [Nat.cast_zero, mul_zero, Real.sqrt_zero]
  linarith

/-- **The soundness error at `m = 25`** for a statement shape in range, under `κ`: at most
`2^-205 + κ + 3368·√κ`. -/
theorem soundError_le_of_25 (h25 : I.S.m = 25) (hst : (I.S.shape I.mPts).InRange)
    (h : I.FindersBelow H E Lf σ κ) :
    I.soundError H E Lf σ ≤ (2 : ℝ) ^ (-(205 : ℝ)) + κ + 3368 * Real.sqrt κ := by
  have hs := I.hsch
  rw [h25] at hs
  have hr := rewindSum_25 (levels25_fast100 hs)
  obtain ⟨hL, hQ⟩ := level0_of_25 I h25
  have h0 : Real.sqrt (2 ^ (I.l₀.logLen + 1) * (I.l₀.queries : ℝ)) ≤ 18899 / 10 := by
    rw [hL, hQ]
    exact Real.sqrt_le_iff.2 ⟨by norm_num, by norm_num⟩
  have ht := tableError_le I.S I.hsch I.mPts hst
  have := soundError_le_kappa H E Lf I σ h
  have := mul_le_mul_of_nonneg_left
    (show 2 * rewindSum I.sch + Real.sqrt (2 ^ (I.l₀.logLen + 1) * (I.l₀.queries : ℝ)) ≤ 3368 by linarith)
    (Real.sqrt_nonneg κ)
  linarith

/-- Flock's knowledge error at `m = 25` and `2^(13+b)` reruns, for finders below `κ`. -/
noncomputable def knowledge25 (κ : ℝ) (b : ℕ) : ℝ :=
  (2 : ℝ) ^ (-(205 : ℝ)) + κ + 1478 * Real.sqrt κ + (2 ^ (13 + b) * κ + (1 / 2) ^ b)

theorem knowledge25_nonneg {κ : ℝ} (hκ : 0 ≤ κ) (b : ℕ) : 0 ≤ knowledge25 κ b := by
  unfold knowledge25
  positivity

/-- **The knowledge error at `m = 25` and `2^(13+b)` reruns** for a statement shape in range, under `κ`: at
most `2^-205 + κ + 1478·√κ + 2^(13+b)·κ + 2^-b`. -/
theorem knowledgeError_le_25 (h25 : I.S.m = 25) (hst : (I.S.shape I.mPts).InRange)
    (h : I.FindersBelow H E Lf σ κ) (b : ℕ) :
    I.knowledgeError H E Lf σ (2 ^ (13 + b)) ≤ knowledge25 κ b := by
  have hs := I.hsch
  rw [h25] at hs
  have hr := rewindSum_25 (levels25_fast100 hs)
  have ht := tableError_le I.S I.hsch I.mPts hst
  have := mul_le_mul_of_nonneg_left (show 2 * rewindSum I.sch ≤ 1478 by linarith) (Real.sqrt_nonneg κ)
  refine (knowledgeError_le_of_25 H E Lf I h25 σ b).trans (add_le_add ?_ (add_le_add (mul_le_mul_of_nonneg_left
    ((adv₀_le_found A H E Lf I.S _ I.hm I.ptLocal I.mPts σ).trans h.level0) (by positivity)) le_rfl))
  linarith [epsMinus_le_kappa H E Lf I σ h]

/-! ## At a setting -/

section Setting

open Verity.Flock.Argument FlockSoundness.Refine
open Rounds (Message)

/-- **The statement has `m = 25` and a shape `tableError_le` covers**: decidable in the statement `Plain.setup`
returns, of which it reads `m`, the circuit's `kLog`, the number of regions and `mPts`. -/
def At25 (t : _root_.Flock.Stmt) : Prop := t.m = 25 ∧ t.c.kLog ≤ 27 ∧ t.regions.size ≤ 1024 ∧ t.mPts ≤ 64

instance instDecidableAt25 (t : _root_.Flock.Stmt) : Decidable (At25 t) := inferInstanceAs (Decidable (_ ∧ _))

variable {s : Setting} {t : _root_.Flock.Stmt} {sch : _root_.Flock.Schedule} {m k0 : ℕ}
  {l₀ l₁ : Accounting.Level} {rest : List Accounting.Level} {ext : ℕ}

/-- The setting's table is at `m = 25` with its shape in range, when its statement is. -/
theorem Scope.at25 (sc : Scope s t sch m k0 l₀ l₁ rest ext) (h : At25 t) :
    sc.table.S.m = 25 ∧ (sc.table.S.shape sc.table.mPts).InRange := by
  have hm := sc.mPts
  simp only [Scope.table, Scope.statement, stmtOf, regionsOf, Statement.shape, Stmt.InRange, List.length_map,
    Array.length_toList]
  exact ⟨h.1, h.2.1, h.2.2.1, hm ▸ h.2.2.2⟩

/-- **`sound_of_setting_play` at `m = 25`, as a number**: on a statement with no witness, Core's execution against any
prover returns the verdict one with probability at most `2^-205 + κ + 3368·√κ`, for every bound `κ` on the collision
probability of the named finders at the strategy the prover gives. -/
theorem sound_of_setting_play_25 {p : Verity.Flock.Plain.Profile} {sample : Lean.Json} {bound : ℕ} {s : Setting}
    (h : setting p sample bound = .ok s) (hT : FlockTags s.profile.files.tags)
    (hc : s.profile.files.count ≤ 1) (hgood : Claims.Json.Good s.sample) :
    ∃ t sch l₀ l₁ rest, Verity.Flock.Plain.setup s.profile s.sample = .ok (s.spec, t) ∧
      ∀ (tb : Table) (l : Security.Ports tb.circuit.Gate 1024), table t = .ok tb → tb.ports = .ok l →
        ∃ P : Premises s t tb l sch (schedOf sch).m (schedOf sch).k0 l₀ l₁ rest (schedOf sch).ext,
          At25 t → ∀ (σ : Rounds.Execution.Strategy) (first : Message), (¬∃ wit, (tb.statement l).Holds Op.eval wit) →
            ∀ κ : ℝ, P.scope.table.FindersBelow H512 enc512 leaf512
              (P.strategy (numbered (remembered s.schedule.turns σ)) first) κ →
            Claims.Pr (fun ω : Live s => (playAt s first σ ω).1 () = some [true]) ≤
              (2 : ℝ) ^ (-(205 : ℝ)) + κ + 3368 * Real.sqrt κ := by
  obtain ⟨t, sch, l₀, l₁, rest, hs, hP⟩ := sound_of_setting_play h hT hc hgood
  refine ⟨t, sch, l₀, l₁, rest, hs, fun tb l htab hl => ?_⟩
  obtain ⟨P, sound⟩ := hP tb l htab hl
  exact ⟨P, fun h25 σ first hno κ hκ => (sound σ first hno).trans
    (soundError_le_of_25 H512 enc512 leaf512 P.scope.table _ (P.scope.at25 h25).1 (P.scope.at25 h25).2 hκ)⟩

/-- **`knowledge_sound_of_setting_play` at `m = 25` and `2^(13+b)` reruns, as a number**: the bound
`2^-205 + κ + 1478·√κ + 2^(13+b)·κ + 2^-b`, for every bound `κ` on the collision probability of the named finders at
the strategy the prover gives. -/
theorem knowledge_sound_of_setting_play_25 {p : Verity.Flock.Plain.Profile} {sample : Lean.Json} {bound : ℕ}
    {s : Setting} (h : setting p sample bound = .ok s) (hT : FlockTags s.profile.files.tags)
    (hc : s.profile.files.count ≤ 1) (hgood : Claims.Json.Good s.sample) :
    ∃ t sch l₀ l₁ rest, Verity.Flock.Plain.setup s.profile s.sample = .ok (s.spec, t) ∧
      ∀ (tb : Table) (l : Security.Ports tb.circuit.Gate 1024), table t = .ok tb → tb.ports = .ok l →
        ∃ P : Premises s t tb l sch (schedOf sch).m (schedOf sch).k0 l₀ l₁ rest (schedOf sch).ext, At25 t →
          ∀ (ha : PlanAgrees P.scope.table.S.m P.scope.table.S.kLog (2 * P.scope.table.S.regions.length + 2)) (b : ℕ),
            RerunKnowledgeWithin (playAt s) (fun run => run.1 () = some [true]) ((tb.statement l).Holds Op.eval)
              (2 ^ (13 + b)) fun Pv first bounded => ∀ κ : ℝ, P.scope.table.FindersBelow H512 enc512 leaf512
                (tablePlay s.spec.dg (recordWire s.spec.mPts) P.scope P.scope.roundMsgs
                  (numbered (remembered s.schedule.turns (Pv first))) first (P.scope.plan_of_setting h ha)).strategy κ →
                bounded (knowledge25 κ b) := by
  obtain ⟨t, sch, l₀, l₁, rest, hs, hP⟩ := knowledge_sound_of_setting_play h hT hc hgood
  refine ⟨t, sch, l₀, l₁, rest, hs, fun tb l htab hl => ?_⟩
  obtain ⟨P, ks⟩ := hP tb l htab hl
  refine ⟨P, fun h25 ha b => ?_⟩
  obtain ⟨Ex, hEx, bounded⟩ := ks ha (2 ^ (13 + b)) Nat.one_le_two_pow
  exact ⟨Ex, hEx, fun Pv x κ hκ c₀ s₀ => (bounded Pv x c₀ s₀).trans
    (knowledgeError_le_25 H512 enc512 leaf512 P.scope.table _ (P.scope.at25 h25).1 (P.scope.at25 h25).2 hκ b)⟩

end Setting

section Spot

open Verity.Security Verity.Security.Sampled Verity.SPOT Verity.Flock.Argument
open FlockSoundness.Refine (H512 enc512 leaf512)

/-- A layout's design selects one child. -/
theorem design_single {Op' : ℕ → Type} {D' : CircuitDescription Op'} (L : PortLayout D')
    (w : Fin L.blocks × Fin L.children) : (L.design.selected w).length ≤ 1 := by
  simp [SPOT.Table.selected, PortLayout.design]

/-- **A child's knowledge error at `m = 25` and `2^(13+b)` reruns**, for a statement in range and finders
below `κ` at the strategy the instance's simulation gives the prover. -/
theorem Instance.error_le_25 {Q : Type} {G : Q → Instance} (q : Q) (prover : Rounds.Reply Ask) (h25 : At25 (G q).stmt)
    {κ : ℝ} (hκ : (G q).scope.table.FindersBelow H512 enc512 leaf512 ((G q).simulates.strategy prover) κ) (b : ℕ)
    {reruns : ℕ} (hre : reruns = 2 ^ (13 + b)) :
    Argued.error (fun q => (G q).argued) reruns q prover ≤ knowledge25 κ b := by
  subst hre
  exact knowledgeError_le_25 H512 enc512 leaf512 (G q).scope.table _ ((G q).scope.at25 h25).1
    ((G q).scope.at25 h25).2 hκ b

end Spot

end FlockArgument
