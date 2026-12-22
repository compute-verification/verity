import Proofs.Flock.Argument.Headline
import Proofs.Flock.Argument.TwoStage
import Proofs.Flock.Argument.Table.Collisions
import Proofs.Flock.Argument.Table.Numbers

/-!
# The headlines' errors as numbers

* Any table: `soundError` and `knowledgeError` under one bound `κ` on the collision probability of every
  finder `soundError_le_found` names (`FindersBelow`) are the oracle term, `κ`, and `√κ` times a coefficient
  of the schedule alone (`soundError_le_kappa`, `knowledgeError_le_kappa`). Under `SHA512CRStrict` at a budget
  `q` for each finder, `κ = q²/2^513` (`FindersBelow.of_CR`); the finders' budgets are not modelled.
* At `m = 25` and a shape in range: `2^-205 + κ + 3368·√κ`, and at `2^(13+b)` reruns
  `2^-205 + κ + 1478·√κ + 2^(13+b)·κ + 2^-b` (`soundError_le_of_25`, `knowledgeError_le_25`).
* At a setting: `sound_of_setting` and `knowledge_sound_of_setting` with those numbers
  (`sound_of_setting_25`, `knowledge_sound_of_setting_25`), under `At25` of the statement the setup returns,
  a decidable condition on its `m`, its circuit's `kLog`, its number of regions and its `mPts`. That `m = 25`
  is not a consequence of `PlanAgrees`, which holds at other sizes too.
* Two-stage SPOT: the last section.
-/

set_option autoImplicit false

namespace FlockArgument

open FlockSoundness FlockSoundness.Model FlockSoundness.Accounting FlockSoundness.Discharge.Exec Verity Verity.Game

variable {F K : Type} [Field F] [Fintype F] [DecidableEq F] [Field K] [Fintype K] [DecidableEq K]
variable {D Sl : Type} [Inhabited D] [Inhabited Sl] {A : Arith F K}

/-- The rewinding coefficient of a schedule: `√(2^logLen·Q)` summed over its levels after the first. -/
noncomputable def rewindSum (sch : Schedule) : ℝ :=
  ∑ ℓ ∈ Finset.Icc 1 sch.levels.length, Real.sqrt (2 ^ (lvOf sch ℓ).logLen * (lvOf sch ℓ).queries)

/-- **`κ` bounds the collision probability of every finder `soundError_le_found` names** at the prover `σ`:
level 0's, the self-clash's, and every repetition and level's. The finders' hash budgets are not modelled. -/
structure PlainTable.FindersBelow (I : PlainTable A) (H : List UInt8 → D) (E : Merkle.Enc (List F) D)
    (Lf : Merkle.Leaf (List F) Sl D H) (σ : Strategy (I.game H E Lf)) (κ : ℝ) : Prop where
  level0 : found H (adv₀FinderL A H E Lf I.S I.sch I.hm I.ptLocal I.mPts σ) ≤ κ
  self : found H (selfFinderL A H E Lf I.S I.sch I.hm I.ptLocal I.mPts σ) ≤ κ
  levels : ∀ r ℓ,
    found H (advRFinderL A H E Lf I.S I.m I.k0 I.l₀ I.l₁ I.rest I.ext I.hk0 I.hm I.ptLocal I.mPts r ℓ σ) ≤ κ

variable (H : List UInt8 → D) (E : Merkle.Enc (List F) D) (Lf : Merkle.Leaf (List F) Sl D H) (I : PlainTable A)
  (σ : Strategy (I.game H E Lf)) {κ : ℝ}

/-- The rewinding terms of every repetition and level are at most `√κ·2·rewindSum`. -/
theorem rewinding_le_kappa (h : I.FindersBelow H E Lf σ κ) :
    ∑ r ∈ Finset.range 2, ∑ ℓ ∈ Finset.Icc 1 (I.l₀ :: I.l₁ :: I.rest).length,
        Real.sqrt (2 ^ (lvOf I.sch ℓ).logLen * (lvOf I.sch ℓ).queries *
          found H (advRFinderL A H E Lf I.S I.m I.k0 I.l₀ I.l₁ I.rest I.ext I.hk0 I.hm I.ptLocal I.mPts r ℓ σ)) ≤
      Real.sqrt κ * (2 * rewindSum I.sch) := by
  have step : ∀ r ∈ Finset.range 2, ∑ ℓ ∈ Finset.Icc 1 (I.l₀ :: I.l₁ :: I.rest).length,
        Real.sqrt (2 ^ (lvOf I.sch ℓ).logLen * (lvOf I.sch ℓ).queries *
          found H (advRFinderL A H E Lf I.S I.m I.k0 I.l₀ I.l₁ I.rest I.ext I.hk0 I.hm I.ptLocal I.mPts r ℓ σ)) ≤
      Real.sqrt κ * rewindSum I.sch := by
    intro r _
    unfold rewindSum
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun ℓ _ => ?_
    rw [mul_comm (Real.sqrt κ), ← Real.sqrt_mul (by positivity)]
    exact Real.sqrt_le_sqrt (mul_le_mul_of_nonneg_left (h.levels r ℓ) (by positivity))
  refine (Finset.sum_le_sum step).trans (le_of_eq ?_)
  simp
  ring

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
    refine Real.sqrt_le_sqrt ?_
    calc (2 : ℝ) ^ I.l₀.logLen * (2 * I.l₀.queries) *
          found H (adv₀FinderL A H E Lf I.S I.sch I.hm I.ptLocal I.mPts σ)
        ≤ 2 ^ I.l₀.logLen * (2 * I.l₀.queries) * κ := mul_le_mul_of_nonneg_left h.level0 (by positivity)
      _ = 2 ^ (I.l₀.logLen + 1) * I.l₀.queries * κ := by ring
  have := soundError_le_found H E Lf I σ
  have := rewinding_le_kappa H E Lf I σ h
  have := h.self
  linarith

/-- **The knowledge error under `κ`** at `reruns` reruns: at most the oracle term, plus `κ`, plus
`√κ·2·rewindSum`, plus `reruns·κ + 2^logLen₀/(e·reruns)`. -/
theorem knowledgeError_le_kappa (h : I.FindersBelow H E Lf σ κ) (reruns : ℕ) :
    I.knowledgeError H E Lf σ reruns ≤
      tableError I.sch (I.S.shape I.mPts) + κ + Real.sqrt κ * (2 * rewindSum I.sch) +
        (reruns * κ + 2 ^ I.l₀.logLen / (Real.exp 1 * reruns)) := by
  have := knowledgeError_le_found H E Lf I σ reruns
  have := rewinding_le_kappa H E Lf I σ h
  have := h.self
  have : (reruns : ℝ) * found H (adv₀FinderL A H E Lf I.S I.sch I.hm I.ptLocal I.mPts σ) ≤ reruns * κ :=
    mul_le_mul_of_nonneg_left h.level0 (Nat.cast_nonneg _)
  linarith

omit [Inhabited Sl] in
/-- The knowledge error is no negative number. -/
theorem PlainTable.knowledgeError_nonneg (reruns : ℕ) :
    0 ≤ I.knowledgeError H E Lf σ reruns := by
  have h0 : 0 ≤ adv₀L A H E Lf I.S I.sch I.hm I.ptLocal I.mPts σ := by
    unfold adv₀L expect₂
    exact expect_nonneg (fun _ => expect_nonneg (fun _ => ind_nonneg _ _) _ _) _ _
  unfold PlainTable.knowledgeError
  have := I.epsMinus_nonneg H E Lf σ
  positivity

/-! ## At `m = 25` -/

omit [Fintype F] [DecidableEq F] [Fintype K] [DecidableEq K] [Inhabited D] [Inhabited Sl] in
/-- **The rewinding coefficient at `m = 25`** is at most `738.98`: levels 1 to 3 have `2^11`, `2^9`, `2^7`
symbols and `106`, `71`, `53` queries. -/
theorem rewindSum_25 {sch : Schedule} (h : fast100 25 = some sch) : rewindSum sch ≤ 73898 / 100 := by
  obtain rfl : Accounting.mk 25 6 [12, 9, 6, 3] 3 = sch := Option.some.inj h
  have hlen : (Accounting.mk 25 6 [12, 9, 6, 3] 3).levels.length = 4 := by decide
  have l1 : (lvOf (Accounting.mk 25 6 [12, 9, 6, 3] 3) 1).logLen = 11 := by decide
  have q1 : (lvOf (Accounting.mk 25 6 [12, 9, 6, 3] 3) 1).queries = 106 := by decide
  have l2 : (lvOf (Accounting.mk 25 6 [12, 9, 6, 3] 3) 2).logLen = 9 := by decide
  have q2 : (lvOf (Accounting.mk 25 6 [12, 9, 6, 3] 3) 2).queries = 71 := by decide
  have l3 : (lvOf (Accounting.mk 25 6 [12, 9, 6, 3] 3) 3).logLen = 7 := by decide
  have q3 : (lvOf (Accounting.mk 25 6 [12, 9, 6, 3] 3) 3).queries = 53 := by decide
  have q4 : (lvOf (Accounting.mk 25 6 [12, 9, 6, 3] 3) 4).queries = 0 := by decide
  have hI : Finset.Icc 1 4 = ({1, 2, 3, 4} : Finset ℕ) := by decide
  unfold rewindSum
  rw [hlen, hI, Finset.sum_insert (by decide), Finset.sum_insert (by decide), Finset.sum_insert (by decide),
    Finset.sum_singleton, l1, q1, l2, q2, l3, q3, q4]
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
  have hr := rewindSum_25 hs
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

/-- **The knowledge error at `m = 25` and `2^(13+b)` reruns** for a statement shape in range, under `κ`: at
most `2^-205 + κ + 1478·√κ + 2^(13+b)·κ + 2^-b`. -/
theorem knowledgeError_le_25 (h25 : I.S.m = 25) (hst : (I.S.shape I.mPts).InRange)
    (h : I.FindersBelow H E Lf σ κ) (b : ℕ) :
    I.knowledgeError H E Lf σ (2 ^ (13 + b)) ≤
      (2 : ℝ) ^ (-(205 : ℝ)) + κ + 1478 * Real.sqrt κ + (2 ^ (13 + b) * κ + (1 / 2) ^ b) := by
  have hs := I.hsch
  rw [h25] at hs
  have hr := rewindSum_25 hs
  obtain ⟨hL, -⟩ := level0_of_25 I h25
  have ht := tableError_le I.S I.hsch I.mPts hst
  have hk := knowledgeError_le_kappa H E Lf I σ h (2 ^ (13 + b))
  rw [hL] at hk
  have he : (1 : ℝ) ≤ Real.exp 1 := Real.one_le_exp (by norm_num)
  have hc : ((2 ^ (13 + b) : ℕ) : ℝ) = 2 ^ (13 + b) := by push_cast; rfl
  rw [hc] at hk
  have hlist : (2 : ℝ) ^ 13 / (Real.exp 1 * 2 ^ (13 + b)) ≤ (1 / 2) ^ b := by
    rw [div_le_iff₀ (by positivity), pow_add]
    calc (2 : ℝ) ^ 13 = (1 / 2) ^ b * (1 * (2 ^ 13 * 2 ^ b)) := by
          rw [one_div, inv_pow]; field_simp
      _ ≤ (1 / 2) ^ b * (Real.exp 1 * (2 ^ 13 * 2 ^ b)) := by gcongr
  have := mul_le_mul_of_nonneg_left (show 2 * rewindSum I.sch ≤ 1478 by linarith) (Real.sqrt_nonneg κ)
  exact hk.trans (add_le_add (add_le_add (add_le_add ht le_rfl) (by rw [mul_comm (1478 : ℝ)]; exact this))
    (add_le_add le_rfl hlist))

/-- **Under `SHA512CRStrict` at the budget `q` for each named finder, `κ = q²/2^513`.** `Finder.CR` does not
check that a finder stays within `q` evaluations: whoever instantiates it states an honest budget. -/
theorem PlainTable.FindersBelow.of_CR {q : ℝ}
    (h₀ : (adv₀FinderL A H E Lf I.S I.sch I.hm I.ptLocal I.mPts σ).CR H q)
    (hs : (selfFinderL A H E Lf I.S I.sch I.hm I.ptLocal I.mPts σ).CR H q)
    (hR : ∀ r ℓ,
      (advRFinderL A H E Lf I.S I.m I.k0 I.l₀ I.l₁ I.rest I.ext I.hk0 I.hm I.ptLocal I.mPts r ℓ σ).CR H q) :
    I.FindersBelow H E Lf σ (q ^ 2 / 2 ^ (513 : ℝ)) :=
  ⟨h₀.le, hs.le, fun r ℓ => (hR r ℓ).le⟩

/-! ## At a setting -/

section Setting

open Verity.Flock.Argument FlockSoundness.Refine
open Rounds (Message)

/-- **The statement has `m = 25` and a shape `tableError_le` covers**: decidable in the statement `Plain.setup`
returns, of which it reads `m`, the circuit's `kLog`, the number of regions and `mPts`. -/
def At25 (t : _root_.Flock.Stmt) : Prop := t.m = 25 ∧ t.c.kLog ≤ 27 ∧ t.regions.size ≤ 1024 ∧ t.mPts ≤ 64

instance (t : _root_.Flock.Stmt) : Decidable (At25 t) := inferInstanceAs (Decidable (_ ∧ _))

variable {s : Setting} {t : _root_.Flock.Stmt} {tb : Table} {l : Security.Ports tb.circuit.Gate 1024}
  {sch : _root_.Flock.Schedule} {m k0 : ℕ} {l₀ l₁ : Accounting.Level} {rest : List Accounting.Level} {ext : ℕ}
  (P : Premises s t tb l sch m k0 l₀ l₁ rest ext)

/-- The setting's table is at `m = 25` with its shape in range, when its statement is. -/
theorem Scope.at25 (sc : Scope s t sch m k0 l₀ l₁ rest ext) (h : At25 t) :
    sc.table.S.m = 25 ∧ (sc.table.S.shape sc.table.mPts).InRange := by
  have hm := sc.mPts
  simp only [Scope.table, Scope.statement, stmtOf, regionsOf, Statement.shape, Stmt.InRange, List.length_map,
    Array.length_toList]
  exact ⟨h.1, h.2.1, h.2.2.1, hm ▸ h.2.2.2⟩

/-- **Soundness at Core's run, as a number**: for a statement at `m = 25` in range and a bound `κ` on the
collision probability of the named finders at the strategy the prover gives, Core's run is accepted on a
statement with no witness with probability at most `2^-205 + κ + 3368·√κ`. -/
theorem Premises.sound_25 (hgood : Claims.Json.Good s.sample) (h25 : At25 t) (prover : Rounds.Reply Ask)
    (first : Message) (hno : ¬∃ wit, (tb.statement l).Holds Op.eval wit) {κ : ℝ}
    (hκ : P.scope.table.FindersBelow H512 enc512 leaf512 (P.strategy prover first) κ) :
    Claims.Pr (accepts s prover first) ≤ (2 : ℝ) ^ (-(205 : ℝ)) + κ + 3368 * Real.sqrt κ :=
  (P.sound hgood prover first hno).trans
    (soundError_le_of_25 H512 enc512 leaf512 P.scope.table _ (P.scope.at25 h25).1 (P.scope.at25 h25).2 hκ)

/-- **Knowledge soundness at Core's run, as a number**: `Premises.knowledge_sound_family` at `2^(13+b)` reruns
for a statement at `m = 25` in range, the bound read as `2^-205 + κ + 1478·√κ + 2^(13+b)·κ + 2^-b` for every
bound `κ` on the collision probability of the named finders at the strategy that follows the prover. -/
theorem Premises.knowledge_sound_25
    (hplan : repCoins P.scope.table.S.m P.scope.table.S.kLog P.scope.table.sch
      (2 * P.scope.table.S.regions.length + 2) = s.schedule.plan)
    (hgood : Claims.Json.Good s.sample) (h25 : At25 t) (b : ℕ) :
    Security.KnowledgeSound (Statement := Message) (Prover := Message → Rounds.Reply Ask)
      (Seed := Message → Fin (2 ^ (13 + b)) → Live s) (fun _ wit => (tb.statement l).Holds Op.eval wit) id
      (fun Pv (c : Message → Live s) first => runAt s first (Pv first) (c first))
      (fun _ run => Accepted s run)
      (fun Ex => ∀ x seed oracle, (Ex x seed).reruns oracle = 2 ^ (13 + b))
      (fun Pv first ev => ∀ κ : ℝ, P.scope.table.FindersBelow H512 enc512 leaf512
          (tablePlay s.spec.dg (recordWire s.spec.mPts) P.scope P.scope.roundMsgs (Pv first) first hplan).strategy κ →
        ∀ (c₀ : Message → Live s) (s₀ : Message → Fin (2 ^ (13 + b)) → Live s),
          Claims.Pr (fun r : Live s × (Fin (2 ^ (13 + b)) → Live s) =>
              ev (@Function.update _ _ (Classical.decEq _) c₀ first r.1,
                @Function.update _ _ (Classical.decEq _) s₀ first r.2)) ≤
            (2 : ℝ) ^ (-(205 : ℝ)) + κ + 1478 * Real.sqrt κ + (2 ^ (13 + b) * κ + (1 / 2) ^ b)) := by
  obtain ⟨Ex, hEx, hS⟩ := P.knowledge_sound_family hplan hgood (2 ^ (13 + b)) Nat.one_le_two_pow
  exact ⟨Ex, hEx, fun Pv x κ hκ c₀ s₀ => (hS Pv x c₀ s₀).trans
    (knowledgeError_le_25 H512 enc512 leaf512 P.scope.table _ (P.scope.at25 h25).1 (P.scope.at25 h25).2 hκ b)⟩

/-- **`sound_of_setting` as a number.** For a setting `Session.setting` builds at the plain tag class, whose
statement is at `m = 25` in range (`At25`, decidable): Core's run is accepted on a statement with no witness
with probability at most `2^-205 + κ + 3368·√κ`, for every bound `κ` on the collision probability of the
named finders at the strategy the prover gives. The finders' hash budgets are not modelled; under
`SHA512CRStrict` at a budget `q` for each, `κ = q²/2^513` (`PlainTable.FindersBelow.of_CR`). -/
theorem sound_of_setting_25 {p : Verity.Flock.Plain.Profile} {sample : Lean.Json} {bound : ℕ} {s : Setting}
    (h : setting p sample bound = .ok s) (hT : PlainTags s.profile.files.tags)
    (hc : s.profile.files.count ≤ 1) (hgood : Claims.Json.Good s.sample) :
    ∃ t sch l₀ l₁ rest, Verity.Flock.Plain.setup s.profile s.sample = .ok (s.spec, t) ∧
      ∀ (tb : Table) (l : Security.Ports tb.circuit.Gate 1024), table t = .ok tb → tb.ports = .ok l →
        ∃ P : Premises s t tb l sch (schedOf sch).m (schedOf sch).k0 l₀ l₁ rest (schedOf sch).ext,
          At25 t → ∀ (prover : Rounds.Reply Ask) (first : Message),
            (¬∃ wit, (tb.statement l).Holds Op.eval wit) → ∀ κ : ℝ,
            P.scope.table.FindersBelow H512 enc512 leaf512 (P.strategy prover first) κ →
              Claims.Pr (accepts s prover first) ≤ (2 : ℝ) ^ (-(205 : ℝ)) + κ + 3368 * Real.sqrt κ := by
  obtain ⟨t, sch, l₀, l₁, rest, hs, hP⟩ := premises_of_setting h hT hc
  exact ⟨t, sch, l₀, l₁, rest, hs, fun tb l htab hl => ⟨hP tb l htab hl, fun h25 prover first hno κ hκ =>
    (hP tb l htab hl).sound_25 hgood h25 prover first hno hκ⟩⟩

/-- **`knowledge_sound_of_setting` as a number.** For such a setting at `m = 25` in range whose plan is the
game's coins (`PlanAgrees`), at `2^(13+b)` reruns: Core's `KnowledgeSound` with the bound
`2^-205 + κ + 1478·√κ + 2^(13+b)·κ + 2^-b`, for every bound `κ` on the collision probability of the named
finders at the strategy that follows the prover. -/
theorem knowledge_sound_of_setting_25 {p : Verity.Flock.Plain.Profile} {sample : Lean.Json} {bound : ℕ}
    {s : Setting} (h : setting p sample bound = .ok s) (hT : PlainTags s.profile.files.tags)
    (hc : s.profile.files.count ≤ 1) (hgood : Claims.Json.Good s.sample) :
    ∃ t sch l₀ l₁ rest, Verity.Flock.Plain.setup s.profile s.sample = .ok (s.spec, t) ∧
      ∀ (tb : Table) (l : Security.Ports tb.circuit.Gate 1024), table t = .ok tb → tb.ports = .ok l →
        ∃ P : Premises s t tb l sch (schedOf sch).m (schedOf sch).k0 l₀ l₁ rest (schedOf sch).ext,
          At25 t →
          ∀ (ha : PlanAgrees P.scope.table.S.m P.scope.table.S.kLog (2 * P.scope.table.S.regions.length + 2))
            (b : ℕ),
            Security.KnowledgeSound (Statement := Message) (Prover := Message → Rounds.Reply Ask)
              (Seed := Message → Fin (2 ^ (13 + b)) → Live s) (fun _ wit => (tb.statement l).Holds Op.eval wit) id
              (fun Pv (c : Message → Live s) first => runAt s first (Pv first) (c first))
              (fun _ run => Accepted s run)
              (fun Ex => ∀ x seed oracle, (Ex x seed).reruns oracle = 2 ^ (13 + b))
              (fun Pv first ev => ∀ κ : ℝ, P.scope.table.FindersBelow H512 enc512 leaf512
                  (tablePlay s.spec.dg (recordWire s.spec.mPts) P.scope P.scope.roundMsgs (Pv first) first
                    (P.scope.plan_of_setting h ha)).strategy κ →
                ∀ (c₀ : Message → Live s) (s₀ : Message → Fin (2 ^ (13 + b)) → Live s),
                  Claims.Pr (fun r : Live s × (Fin (2 ^ (13 + b)) → Live s) =>
                      ev (@Function.update _ _ (Classical.decEq _) c₀ first r.1,
                        @Function.update _ _ (Classical.decEq _) s₀ first r.2)) ≤
                    (2 : ℝ) ^ (-(205 : ℝ)) + κ + 1478 * Real.sqrt κ + (2 ^ (13 + b) * κ + (1 / 2) ^ b)) := by
  obtain ⟨t, sch, l₀, l₁, rest, hs, hP⟩ := premises_of_setting h hT hc
  exact ⟨t, sch, l₀, l₁, rest, hs, fun tb l htab hl => ⟨hP tb l htab hl, fun h25 ha b =>
    (hP tb l htab hl).knowledge_sound_25 ((hP tb l htab hl).scope.plan_of_setting h ha) hgood h25 b⟩⟩

end Setting

/-! ## Two-stage SPOT

`Bound` (`TwoStage.lean`) is Core's `Extracted.Bounded` at the chain's layout: the accepted runs are at most
the coverage's allowance, the runs charged to the argument, the runs unbound alone and `β`. Here: the runs
unbound alone are none at a design that selects one child (`alone_eq_zero`, `design_single`), the layout of
`blocks` pairs has `5·blocks` entries (`chain_entries`: 80 at sixteen), and the count that remains
(`accepted_le`, `accepted_rate`).

`Extracted.pairs` counts ordered pairs of runs of the joint experiment that read one entry two ways: over the
stage-one entries, pairs of any two runs; over the stage-two entries, pairs of two runs under one first
sample. `Extracted.unbound_collides` makes each a collision of `rowCommitment`. No theorem bounds the count.

OPEN, the lemma that would: for the extracted `y` of `Bound` at a prover `p` and `reruns`,
`∃ Fd : Finder Pair, (y.pairs trials one two : ℝ) ≤ 80 · (s.joint trials).length ^ 2 · found H512 Fd`,
where `Fd` plays the prover's runs for two points of the joint experiment, extracts from both, and outputs
the two openings of the first entry they read two ways. Its caller is `accepted_rate`, in place of `pairs`.
It needs the extractor's reruns as plays of one game (`Simulates` gives each run, not the pair) and that a
collision of `rowCommitment` is a collision of SHA-512 (`IsColl H512`).
-/

section TwoStage

open Verity.Security Verity.Security.Sampled Verity.SPOT Verity.Flock.Argument

variable {A' R' B' Q' Blind : Type} {Op' : ℕ → Type} {width : ℕ} {s : SPOT.SamplingDesign A' R' B'}
  {D' : CircuitDescription Op'} {commit : Commitment Blind width} {eval : ∀ {n}, Op' n → Bits n → Bool}

/-- **No run is unbound alone at a design that selects one child or none**: a run then has one reading of
an entry at most. -/
theorem alone_eq_zero (x : Extracted s Q' D' commit eval) (single : ∀ w, (s.selected w).length ≤ 1)
    (trials : List Q') (one : List (Entry D'.Gate width)) (two : A' → List (Entry D'.Gate width)) :
    x.alone trials one two = 0 := by
  refine hits.zero _ fun u _ ⟨e, _, v, v', ⟨u₁, h₁, hv⟩, ⟨u₂, h₂, hv'⟩, ne⟩ => ne ?_
  rw [List.mem_singleton.1 h₁] at hv
  rw [List.mem_singleton.1 h₂] at hv'
  have hlen : (x.readings u e).length ≤ 1 := by
    unfold Extracted.readings
    have := single u.1
    generalize s.selected u.1 = sel at this ⊢
    rcases sel with _ | ⟨j, _ | ⟨j', rest⟩⟩
    · simp
    · simp only [List.flatMap_cons, List.flatMap_nil, List.append_nil]
      split
      · split <;> simp
      · simp
    · simp at this
  rcases hr : x.readings u e with _ | ⟨a, _ | ⟨b, rest⟩⟩
  · rw [hr] at hv; cases hv
  · rw [hr] at hv hv'
    rw [List.mem_singleton.1 hv, List.mem_singleton.1 hv']
  · rw [hr] at hlen; simp at hlen

/-- A layout's design selects one child. -/
theorem design_single (L : PortLayout D') (w : Fin L.blocks × Fin L.children) :
    (L.design.selected w).length ≤ 1 := by
  simp [SPOT.SamplingDesign.selected, PortLayout.design]

/-- **The chain's layout of `blocks` pairs has `5·blocks` entries**: four stage-one and one stage-two a
block, the factor of `pairs` under `β²` in `Bounded`. -/
theorem chain_entries (c : Chain) (rows : List (List ℕ)) (blocks : ℕ)
    (f : Fin (c.layout rows blocks).blocks → ℕ → Bits 1024)
    (g : Fin (c.layout rows blocks).blocks → ℕ → Bits 1024) :
    ((c.layout rows blocks).first f).length +
      ((c.layout rows blocks).design.first.map fun i => ((c.layout rows blocks).second (g i) i).length).sum =
        5 * blocks := by
  have hb : (c.layout rows blocks).blocks = blocks := rfl
  have one : ∀ j : Fin (c.layout rows blocks).blocks, ((c.layout rows blocks).one j).length = 4 := by
    intro j
    have hj : j.val < blocks := j.isLt
    simp [Chain.layout, hj]
  have two : ∀ j : Fin (c.layout rows blocks).blocks, ((c.layout rows blocks).two j).length = 1 := by
    intro j
    have hj : j.val < blocks := j.isLt
    simp [Chain.layout, hj]
  simp only [PortLayout.first, PortLayout.second, PortLayout.design, List.length_flatMap, List.length_map,
    List.length_zipIdx, one]
  simp only [List.map_const', List.sum_replicate, List.length_finRange, smul_eq_mul]
  have h2 : (List.map (fun i => ((c.layout rows blocks).two i).length)
      (List.finRange (c.layout rows blocks).blocks)).sum = blocks := by
    rw [List.map_congr_left fun i _ => two i]
    simp [hb]
  rw [h2, hb]
  omega

open Classical in
/-- **The accepted runs of two-stage SPOT at rate 31 of 32 and one selected child**, when the incorrect
blocks are harmful: at most `31/32` of the runs, the runs charged to the argument, and the square root of
the entries times `pairs`. -/
theorem accepted_le {x : Extracted s Q' D' commit eval} (single : ∀ w, (s.selected w).length ≤ 1)
    {parent : B' → D'.Gate → Prop} {harmful : (B' → Bool) → Prop} {trials : List Q'}
    {one : List (Entry D'.Gate width)} {two : A' → List (Entry D'.Gate width)}
    {accepted : (A' × R') × Q' → Prop} {K : ℕ}
    (h : x.Bounded parent harmful ⟨31, 32⟩ trials one two accepted K)
    (harm : harmful (fun b => decide (incorrect D' eval (fun g => some (x.first trials one g)) parent b))) :
    (hits (s.joint trials) accepted : ℝ) ≤
      31 / 32 * (s.joint trials).length + K +
        Real.sqrt (((one.length + (s.first.map fun i => (two i).length).sum : ℕ) : ℝ) * x.pairs trials one two) := by
  obtain ⟨β, small, -, survive⟩ := h
  rw [alone_eq_zero x single] at survive
  have hle := survive.resolve_left (fun hn => hn harm)
  have hβ : (β : ℝ) ≤ Real.sqrt (((one.length + (s.first.map fun i => (two i).length).sum : ℕ) : ℝ) *
      x.pairs trials one two) := by
    refine Real.le_sqrt_of_sq_le ?_
    rw [sq]
    exact_mod_cast small
  have ha : ((ErrorRate.allowance ⟨31, 32⟩ (s.joint trials).length : ℕ) : ℝ) ≤ 31 / 32 * (s.joint trials).length := by
    unfold ErrorRate.allowance
    calc (((s.joint trials).length * 31 / 32 : ℕ) : ℝ) ≤ (((s.joint trials).length * 31 : ℕ) : ℝ) / 32 := Nat.cast_div_le
      _ = 31 / 32 * (s.joint trials).length := by push_cast; ring
  have : (hits (s.joint trials) accepted : ℝ) ≤ (ErrorRate.allowance ⟨31, 32⟩ (s.joint trials).length : ℕ) + K + 0 + β := by
    exact_mod_cast hle
  linarith

/-- **The accepted runs with a needed block the extracted traces do not explain** are at most the runs charged
to the argument and `√(entries·pairs)`, where every pair of challenges selects at most one child. -/
theorem unexplained_le {x : Extracted s Q' D' commit eval} (single : ∀ w, (s.selected w).length ≤ 1)
    {parent : B' → D'.Gate → Prop} {harmful : (B' → Bool) → Prop} {trials : List Q'}
    {one : List (Entry D'.Gate width)} {two : A' → List (Entry D'.Gate width)}
    {accepted : (A' × R') × Q' → Prop} {K : ℕ}
    (h : x.Bounded parent harmful ⟨31, 32⟩ trials one two accepted K) :
    (x.unexplained parent trials one two accepted : ℝ) ≤
      K + Real.sqrt (((one.length + (s.first.map fun i => (two i).length).sum : ℕ) : ℝ) * x.pairs trials one two) := by
  obtain ⟨β, small, explained, -⟩ := h
  rw [alone_eq_zero x single] at explained
  have hβ : (β : ℝ) ≤ Real.sqrt (((one.length + (s.first.map fun i => (two i).length).sum : ℕ) : ℝ) *
      x.pairs trials one two) := by
    refine Real.le_sqrt_of_sq_le ?_
    rw [sq]
    exact_mod_cast small
  have : (x.unexplained parent trials one two accepted : ℝ) ≤ K + 0 + β := by exact_mod_cast explained
  linarith

open Classical in
/-- **The same as a probability over the joint experiment**: accepted with probability at most
`31/32 + K/n + √(entries·pairs)/n` over its `n` runs. At sixteen pairs `n = 32·|Ω|`, the entries are 80
and `K` is `⌊ε_know·|Ω|⌋` summed over the 32 pairs of samples, so `K/n` is at most the children's average
knowledge error. -/
theorem accepted_rate {x : Extracted s Q' D' commit eval} (single : ∀ w, (s.selected w).length ≤ 1)
    {parent : B' → D'.Gate → Prop} {harmful : (B' → Bool) → Prop} {trials : List Q'}
    {one : List (Entry D'.Gate width)} {two : A' → List (Entry D'.Gate width)}
    {accepted : (A' × R') × Q' → Prop} {K : ℕ}
    (h : x.Bounded parent harmful ⟨31, 32⟩ trials one two accepted K)
    (harm : harmful (fun b => decide (incorrect D' eval (fun g => some (x.first trials one g)) parent b)))
    (runs : 0 < (s.joint trials).length) :
    (hits (s.joint trials) accepted : ℝ) / (s.joint trials).length ≤
      31 / 32 + K / (s.joint trials).length +
        Real.sqrt (((one.length + (s.first.map fun i => (two i).length).sum : ℕ) : ℝ) * x.pairs trials one two) /
          (s.joint trials).length := by
  have hn : (0 : ℝ) < (s.joint trials).length := by exact_mod_cast runs
  rw [div_le_iff₀ hn]
  have := accepted_le single h harm
  have e : (31 / 32 + (K : ℝ) / (s.joint trials).length +
      Real.sqrt (((one.length + (s.first.map fun i => (two i).length).sum : ℕ) : ℝ) * x.pairs trials one two) /
        (s.joint trials).length) * (s.joint trials).length =
      31 / 32 * (s.joint trials).length + K +
        Real.sqrt (((one.length + (s.first.map fun i => (two i).length).sum : ℕ) : ℝ) * x.pairs trials one two) := by
    field_simp
  rw [e]
  exact this

/-- **The list term of the knowledge error at `m = 25` is below `1/32` above `32·2^13/e` reruns**: the
two-stage bound is below one only if the children's knowledge errors average below `1/32`. -/
theorem list_term_lt {K : ℝ} (h : 32 * 2 ^ 13 / Real.exp 1 < K) : (2 : ℝ) ^ 13 / (Real.exp 1 * K) < 1 / 32 := by
  have he : 0 < Real.exp 1 := Real.exp_pos 1
  have hK : 0 < K := lt_trans (by positivity) h
  rw [div_lt_iff₀ (by positivity)]
  rw [div_lt_iff₀ he] at h
  nlinarith

/-! ### At `BoundOn`

`BoundOn p read reruns acc` gives an extractor `E` and `Extracted.Bounded` of `read.extracted E …` at the
accepting event `acc`; `Bound` is its instance at the abstract run's acceptance. `BoundOn.rate` keeps that `E`
and reads the `Bounded` it comes with as a rate, at sixteen pairs. -/

section AtBound

open Rounds (Message History)
open FlockSoundness.Refine (H512 enc512 leaf512)

/-- Floors of nonnegative numbers times `N`, summed over a list of lists, are at most `N` times the sum. -/
theorem floors_le {ι κ' : Type} (l : List ι) (sel : ι → List κ') (f : ι → κ' → ℝ) (N : ℝ) (hN : 0 ≤ N)
    (hf : ∀ w j, 0 ≤ f w j) :
    (((l.map fun w => ((sel w).map fun j => ⌊f w j * N⌋₊).sum).sum : ℕ) : ℝ) ≤
      N * (l.map fun w => ((sel w).map (f w)).sum).sum := by
  have inner : ∀ w, ((((sel w).map fun j => ⌊f w j * N⌋₊).sum : ℕ) : ℝ) ≤ N * ((sel w).map (f w)).sum := by
    intro w
    induction sel w with
    | nil => simp
    | cons j t ih =>
      simp only [List.map_cons, List.sum_cons, Nat.cast_add, mul_add]
      have := Nat.floor_le (mul_nonneg (hf w j) hN)
      linarith
  induction l with
  | nil => simp
  | cons w t ih =>
    simp only [List.map_cons, List.sum_cons, Nat.cast_add, mul_add]
    linarith [inner w]

/-- A sum over a list of one-element lists, each term at most `C`, is at most the length times `C`. -/
theorem sums_le {ι κ' : Type} (l : List ι) (sel : ι → List κ') (f : ι → κ' → ℝ) (C : ℝ)
    (hsel : ∀ w, (sel w).length = 1) (hf : ∀ w j, f w j ≤ C) :
    (l.map fun w => ((sel w).map (f w)).sum).sum ≤ l.length * C := by
  have inner : ∀ w, ((sel w).map (f w)).sum ≤ C := by
    intro w
    have := hsel w
    rcases hs : sel w with _ | ⟨j, _ | ⟨j', t⟩⟩
    · rw [hs] at this; simp at this
    · simpa using hf w j
    · rw [hs] at this; simp at this
  induction l with
  | nil => simp
  | cons w t ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.cast_add, Nat.cast_one, add_mul, one_mul]
    linarith [inner w]

variable {c : Chain} {blocks : ℕ} {r₁ : List ℕ} {Q : Type} {F : Q → Instance}
  {key : CircuitStatement (c.circuit (2 * blocks)) rowCommitment → Q}

theorem Instance.error_nonneg (reruns : ℕ) (q : Q) (prover : Rounds.Reply Ask) :
    0 ≤ Instance.error F reruns q prover :=
  PlainTable.knowledgeError_nonneg _ _ _ _ _ _

/-- **A child's knowledge error at `m = 25` and `2^(13+b)` reruns**, for a statement in range and finders
below `κ` at the strategy the instance's simulation gives the prover. -/
theorem Instance.error_le_25 (q : Q) (prover : Rounds.Reply Ask) (h25 : At25 (F q).stmt) {κ : ℝ}
    (hκ : (F q).scope.table.FindersBelow H512 enc512 leaf512 ((F q).simulates.strategy prover) κ) (b : ℕ)
    {reruns : ℕ} (hre : reruns = 2 ^ (13 + b)) :
    Instance.error F reruns q prover ≤
      (2 : ℝ) ^ (-(205 : ℝ)) + κ + 1478 * Real.sqrt κ + (2 ^ (13 + b) * κ + (1 / 2) ^ b) := by
  subst hre
  exact knowledgeError_le_25 H512 enc512 leaf512 (F q).scope.table _ ((F q).scope.at25 h25).1
    ((F q).scope.at25 h25).2 hκ b

section Accessed

variable [Fintype Q] {reruns : ℕ}
  {p : Prover ByteArray (Fin blocks) ByteArray (Fin 2) (layout c blocks r₁).design.Child (Rounds.Reply Ask)}
  {read : Reading (layout c blocks r₁).design (c.circuit (2 * blocks)) rowCommitment Op.eval
    (fun st => Instance.Related F (key st))
    (fun w j => (design (layout c blocks r₁)).statement () p.first w.1 (p.second w.1) w.2 j)}
  {acc : (Fin blocks × Fin 2) × (Instance.Coins F × Instance.Seed F reruns) → Prop}

open Classical

/-- **The knowledge errors of a `BoundOn`**: the average over the pairs of samples of the selected child's
knowledge error (`Instance.error`), at sixteen blocks. -/
noncomputable def BoundOn.knowledge (_ : BoundOn p read reruns acc) : ℝ :=
  1 / 32 * ((layout c blocks r₁).design.pairs.map fun w => (((layout c blocks r₁).design.selected w).map fun j =>
    Instance.error F reruns (key ((design (layout c blocks r₁)).statement () p.first w.1 (p.second w.1) w.2 j))
      (p.base w.1 w.2 j)).sum).sum

/-- **The pair term of a `BoundOn`**: `√(80 · pairs) / (32 · |Ω|)`, `pairs` the pairs of trials that together
are unbound at an entry, for what the extractor returns. No finder reduction bounds it yet. -/
noncomputable def BoundOn.pairTerm (h : BoundOn p read reruns acc) : ℝ :=
  Real.sqrt (80 * h.extracted.pairs (trials id)
      ((layout c blocks r₁).first (Verity.Flock.Argument.first (layout c blocks r₁) p.first))
      (fun i => (layout c blocks r₁).second (second (layout c blocks r₁) p.second i) i)) /
    (32 * Fintype.card (Instance.Coins F × Instance.Seed F reruns))

/-- **What a `BoundOn` adds to `31/32`**: its knowledge errors and its pair term. -/
noncomputable def BoundOn.slack (h : BoundOn p read reruns acc) : ℝ := h.knowledge + h.pairTerm

theorem BoundOn.pairTerm_nonneg (h : BoundOn p read reruns acc) : 0 ≤ h.pairTerm := by
  unfold BoundOn.pairTerm
  positivity

theorem BoundOn.knowledge_nonneg (h : BoundOn p read reruns acc) : 0 ≤ h.knowledge := by
  unfold BoundOn.knowledge
  refine mul_nonneg (by norm_num) (List.sum_nonneg fun x hx => ?_)
  obtain ⟨w, -, rfl⟩ := List.mem_map.mp hx
  refine List.sum_nonneg fun y hy => ?_
  obtain ⟨j, -, rfl⟩ := List.mem_map.mp hy
  exact Instance.error_nonneg _ _ _

theorem BoundOn.slack_nonneg (h : BoundOn p read reruns acc) : 0 ≤ h.slack :=
  add_nonneg h.knowledge_nonneg h.pairTerm_nonneg

/-- **`BoundOn` as a rate, at sixteen pairs.** If a block is incorrect at the stage-one trace its extractor
returns (`BoundOn.harm`), the joint experiment's `32·|Ω|` runs are accepted at a rate of at most `31/32`, plus
the average over the 32 pairs of samples of the selected child's knowledge error, plus `√(80·pairs)/(32·|Ω|)`. -/
theorem BoundOn.rate (sixteen : blocks = 16) (h : BoundOn p read reruns acc) (harm : h.harm) :
    (hits ((layout c blocks r₁).design.joint (trials id)) acc : ℝ) /
        (32 * Fintype.card (Instance.Coins F × Instance.Seed F reruns)) ≤ 31 / 32 + h.slack := by
  have hB := (Classical.choose_spec h).2
  refine (show (let L := layout c blocks r₁
      let y := read.extracted (Classical.choose h) fun w j ω =>
        Instance.run F (p.base w.1 w.2 j) ω (key ((design L).statement () p.first w.1 (p.second w.1) w.2 j))
      1 ≤ L.bad (fun b => decide (incorrect (c.circuit (2 * blocks)) Op.eval
          (fun g => some (y.first (trials id) (L.first (Verity.Flock.Argument.first L p.first)) g)) L.parent b)) →
        (hits (L.design.joint (trials id)) acc : ℝ) /
            (32 * Fintype.card (Instance.Coins F × Instance.Seed F reruns)) ≤
          31 / 32 +
            (1 / 32 * (L.design.pairs.map fun w => ((L.design.selected w).map fun j =>
              Instance.error F reruns (key ((design L).statement () p.first w.1 (p.second w.1) w.2 j))
                (p.base w.1 w.2 j)).sum).sum +
            Real.sqrt (80 * y.pairs (trials id) (L.first (Verity.Flock.Argument.first L p.first))
              (fun i => L.second (second L p.second i) i)) /
              (32 * Fintype.card (Instance.Coins F × Instance.Seed F reruns)))) from ?_) harm
  intro L y harm
  rw [← add_assoc]
  subst sixteen
  have hN : 0 < Fintype.card (Instance.Coins F × Instance.Seed F reruns) := Fintype.card_pos
  have hpairs : L.design.pairs.length = 32 := by
    simp [SPOT.SamplingDesign.pairs, PortLayout.design, L, Chain.layout]
    rfl
  have hn : (L.design.joint (trials (Ω := Instance.Coins F × Instance.Seed F reruns) id)).length = 32 * Fintype.card (Instance.Coins F × Instance.Seed F reruns) := by
    rw [SPOT.SamplingDesign.joint_length, hpairs,
      trials_length (Ω := Instance.Coins F × Instance.Seed F reruns) id]
  have hent := chain_entries c [(List.range c.first).map (· + 1), r₁, c.out.toList] 16
    (Verity.Flock.Argument.first L p.first) (fun i => second L p.second i)
  have hK := floors_le L.design.pairs L.design.selected
    (fun w j => Instance.error F reruns (key ((design L).statement () p.first w.1 (p.second w.1) w.2 j))
      (p.base w.1 w.2 j))
    (Fintype.card (Instance.Coins F × Instance.Seed F reruns) : ℝ) (Nat.cast_nonneg _)
    (fun w j => Instance.error_nonneg _ _ _)
  have hr := accepted_rate (design_single L) hB harm (by rw [hn]; omega)
  rw [hn] at hr
  have e80 : ((List.length ((layout c 16 r₁).first (Verity.Flock.Argument.first (layout c 16 r₁) p.first)) +
      (List.map (fun i => List.length ((layout c 16 r₁).second (second (layout c 16 r₁) p.second i) i))
        L.design.first).sum : ℕ) : ℝ) = 80 := by exact_mod_cast hent
  rw [e80] at hr
  simp only [Nat.cast_mul, Nat.cast_ofNat] at hr
  have hpos : (0 : ℝ) < 32 * Fintype.card (Instance.Coins F × Instance.Seed F reruns) := by
    have : (0 : ℝ) < Fintype.card (Instance.Coins F × Instance.Seed F reruns) := by exact_mod_cast hN
    positivity
  refine hr.trans (add_le_add (add_le_add le_rfl ?_) le_rfl)
  rw [div_le_iff₀ hpos]
  calc _ ≤ _ := hK
    _ = _ := by ring

/-- **A pair of samples has a needed block the extracted traces do not explain**: for a selected child, no
witness of its statement holds and reads as the stage-one trace extracted over all trials and the stage-two
trace extracted under the pair's block. It reads no trial. -/
def BoundOn.unexplainedAt (h : BoundOn p read reruns acc) (w : Fin blocks × Fin 2) : Prop :=
  ∃ j ∈ (layout c blocks r₁).design.selected w, ¬Explained (c.circuit (2 * blocks)) Op.eval rowCommitment
    (layout c blocks r₁).parent h.extracted.child h.extracted.ports
    (h.extracted.first (trials id)
      ((layout c blocks r₁).first (Verity.Flock.Argument.first (layout c blocks r₁) p.first)))
    (h.extracted.second (trials id)
      ((layout c blocks r₁).first (Verity.Flock.Argument.first (layout c blocks r₁) p.first))
      (fun i => (layout c blocks r₁).second (second (layout c blocks r₁) p.second i) i)) w j

/-- **`BoundOn` on failed extraction, as a rate at sixteen pairs.** The joint experiment's `32·|Ω|` runs are
accepted with a needed block unexplained by what the extractor returns at a rate of at most the knowledge
errors and the pair term: no `31/32`. -/
theorem BoundOn.unexplained_rate (sixteen : blocks = 16) (h : BoundOn p read reruns acc) :
    (hits ((layout c blocks r₁).design.joint (trials id)) (fun u => acc u ∧ h.unexplainedAt u.1) : ℝ) /
        (32 * Fintype.card (Instance.Coins F × Instance.Seed F reruns)) ≤ h.slack := by
  have hB := (Classical.choose_spec h).2
  refine (show (let L := layout c blocks r₁
      let y := read.extracted (Classical.choose h) fun w j ω =>
        Instance.run F (p.base w.1 w.2 j) ω (key ((design L).statement () p.first w.1 (p.second w.1) w.2 j))
      ((y.unexplained L.parent (trials id) (L.first (Verity.Flock.Argument.first L p.first))
          (fun i => L.second (second L p.second i) i) acc : ℕ) : ℝ) /
            (32 * Fintype.card (Instance.Coins F × Instance.Seed F reruns)) ≤
          1 / 32 * (L.design.pairs.map fun w => ((L.design.selected w).map fun j =>
              Instance.error F reruns (key ((design L).statement () p.first w.1 (p.second w.1) w.2 j))
                (p.base w.1 w.2 j)).sum).sum +
            Real.sqrt (80 * y.pairs (trials id) (L.first (Verity.Flock.Argument.first L p.first))
              (fun i => L.second (second L p.second i) i)) /
              (32 * Fintype.card (Instance.Coins F × Instance.Seed F reruns))) from ?_)
  intro L y
  subst sixteen
  have hN : 0 < Fintype.card (Instance.Coins F × Instance.Seed F reruns) := Fintype.card_pos
  have hent := chain_entries c [(List.range c.first).map (· + 1), r₁, c.out.toList] 16
    (Verity.Flock.Argument.first L p.first) (fun i => second L p.second i)
  have hK := floors_le L.design.pairs L.design.selected
    (fun w j => Instance.error F reruns (key ((design L).statement () p.first w.1 (p.second w.1) w.2 j))
      (p.base w.1 w.2 j))
    (Fintype.card (Instance.Coins F × Instance.Seed F reruns) : ℝ) (Nat.cast_nonneg _)
    (fun w j => Instance.error_nonneg _ _ _)
  have hu := unexplained_le (design_single L) hB
  have e80 : ((List.length ((layout c 16 r₁).first (Verity.Flock.Argument.first (layout c 16 r₁) p.first)) +
      (List.map (fun i => List.length ((layout c 16 r₁).second (second (layout c 16 r₁) p.second i) i))
        L.design.first).sum : ℕ) : ℝ) = 80 := by exact_mod_cast hent
  rw [e80] at hu
  have hpos : (0 : ℝ) < 32 * Fintype.card (Instance.Coins F × Instance.Seed F reruns) := by
    have : (0 : ℝ) < Fintype.card (Instance.Coins F × Instance.Seed F reruns) := by exact_mod_cast hN
    positivity
  rw [div_le_iff₀ hpos, add_mul, div_mul_cancel₀ _ hpos.ne']
  calc _ ≤ _ := hu
    _ ≤ _ := by
      refine add_le_add (hK.trans_eq ?_) le_rfl
      ring

/-- **The knowledge errors for children at `m = 25`**, at `reruns = 2^(13+b)`: every instance's statement is
`At25` and its finders are below `κ` at every prover. They are then at most
`2^-205 + κ + 1478·√κ + 2^(13+b)·κ + 2^-b`. With `κ = 0` this is below `1/32` from `b = 6`. -/
theorem BoundOn.knowledge_25 {b : ℕ} (hre : reruns = 2 ^ (13 + b)) (sixteen : blocks = 16)
    (h : BoundOn p read reruns acc) (h25 : ∀ q, At25 (F q).stmt) {κ : ℝ}
    (hκ : ∀ q prover,
      (F q).scope.table.FindersBelow H512 enc512 leaf512 ((F q).simulates.strategy prover) κ) :
    h.knowledge ≤ (2 : ℝ) ^ (-(205 : ℝ)) + κ + 1478 * Real.sqrt κ + (2 ^ (13 + b) * κ + (1 / 2) ^ b) := by
  unfold BoundOn.knowledge
  subst sixteen
  have hpairs : (layout c 16 r₁).design.pairs.length = 32 := by
    simp [SPOT.SamplingDesign.pairs, PortLayout.design, Chain.layout]
    rfl
  have := sums_le (layout c 16 r₁).design.pairs (layout c 16 r₁).design.selected
    (fun w j => Instance.error F reruns (key ((design (layout c 16 r₁)).statement () p.first w.1 (p.second w.1) w.2 j))
      (p.base w.1 w.2 j)) _ (fun w => by simp [SPOT.SamplingDesign.selected, PortLayout.design])
    (fun w j => Instance.error_le_25 _ _ (h25 _) (hκ _ _) b hre)
  rw [hpairs] at this
  push_cast at this
  linarith

/-- **`BoundOn` as a rate for children at `m = 25`**: `BoundOn.rate` with `BoundOn.knowledge_25`. The rate is at
most `31/32 + (2^-205 + κ + 1478·√κ + 2^(13+b)·κ + 2^-b) + √(80·pairs)/(32·|Ω|)`. -/
theorem BoundOn.rate_25 {b : ℕ} (hre : reruns = 2 ^ (13 + b)) (sixteen : blocks = 16)
    (h : BoundOn p read reruns acc) (harm : h.harm) (h25 : ∀ q, At25 (F q).stmt) {κ : ℝ}
    (hκ : ∀ q prover,
      (F q).scope.table.FindersBelow H512 enc512 leaf512 ((F q).simulates.strategy prover) κ) :
    (hits ((layout c blocks r₁).design.joint (trials id)) acc : ℝ) /
        (32 * Fintype.card (Instance.Coins F × Instance.Seed F reruns)) ≤
      31 / 32 + ((2 : ℝ) ^ (-(205 : ℝ)) + κ + 1478 * Real.sqrt κ + (2 ^ (13 + b) * κ + (1 / 2) ^ b)) +
        h.pairTerm := by
  have := h.rate sixteen harm
  have k := h.knowledge_25 hre sixteen h25 hκ
  unfold BoundOn.slack at this
  linarith

end Accessed

end AtBound

end TwoStage

end FlockArgument
