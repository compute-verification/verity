import Proofs.Flock.Argument.Headline
import Proofs.Flock.Argument.Table.Collisions
import Proofs.Flock.Argument.Table.Numbers

/-!
# The headlines' errors as numbers

`soundError` and `knowledgeError` of a table game under one bound `κ` on the collision probability of every
finder `soundError_le_found` names (`FindersBelow`): the oracle term, `κ`, and `√κ` times a coefficient that is
a function of the schedule alone (`soundError_le_kappa`, `knowledgeError_le_kappa`).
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
theorem Premises.at25 (h : At25 t) :
    P.scope.table.S.m = 25 ∧ (P.scope.table.S.shape P.scope.table.mPts).InRange := by
  have hm := P.scope.mPts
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
    (soundError_le_of_25 H512 enc512 leaf512 P.scope.table _ (P.at25 h25).1 (P.at25 h25).2 hκ)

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
    (knowledgeError_le_25 H512 enc512 leaf512 P.scope.table _ (P.at25 h25).1 (P.at25 h25).2 hκ b)⟩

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

end FlockArgument
