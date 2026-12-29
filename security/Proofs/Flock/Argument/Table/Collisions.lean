import Proofs.Flock.Soundness.Discharge.Exec.StrictCRL
import Proofs.Flock.Argument.Table.Game

/-!
# The prover's error terms as collision finders

Each prover term of the table game's two errors is at most the probability that a named finder, built from the prover,
outputs a collision of the Merkle hash `H`, under any leaf scheme: `soundError_le_found`, `knowledgeError_le_found`.
-/

namespace FlockArgument

open FlockSoundness FlockSoundness.Model FlockSoundness.Accounting FlockSoundness.StrictCR
open FlockSoundness.Discharge.Exec Verity Verity.Game

variable {F K : Type} [Field F] [Fintype F] [DecidableEq F] [Field K] [Fintype K] [DecidableEq K]
variable {D Sl : Type}

/-- The probability that the finder `Fd` outputs a collision of `H`. -/
noncomputable def found (H : List UInt8 → D) (Fd : Finder Pair) : ℝ := Fd.ev (ind (IsColl H))

omit [Fintype K] in
/-- The probability that two runs open a level-0 position differently is at most its finder's. -/
theorem adv₀_le_found (A : Arith F K) (H : List UInt8 → D) (E : Merkle.Enc (List F) D)
    (Lf : Merkle.Leaf (List F) Sl D H) (S : Statement) (sch : Schedule) (hm : 13 ≤ S.m) (ptLocal mPts : ℕ)
    (σ : Strategy (tableCL A H E Lf S sch hm ptLocal mPts)) :
    adv₀L A H E Lf S sch hm ptLocal mPts σ ≤ found H (adv₀FinderL A H E Lf S sch hm ptLocal mPts σ) :=
  expect₂_conflict_le H (tableCmpL A H E Lf S sch hm ptLocal mPts σ.1) σ.2 (op₀L H E Lf sch σ.1)
    (op₀LPair H E Lf sch σ.1) fun _ _ h => op₀L_conflict_collision h

/-- The probability that two runs open a position of level `ℓ` of repetition `r` differently is at most its finder's. -/
theorem advR_le_found [Inhabited D] [Inhabited Sl] (A : Arith F K) (H : List UInt8 → D)
    (E : Merkle.Enc (List F) D) (Lf : Merkle.Leaf (List F) Sl D H) (S : Statement) (m k0 : ℕ) (l₀ l₁ : Level)
    (rest : List Level) (ext : ℕ) (hk0 : l₀.lanes = k0) (hm : 13 ≤ S.m) (ptLocal mPts : ℕ) (r ℓ : ℕ)
    (σ : Strategy (tableCL A H E Lf S ⟨m, k0, l₀ :: l₁ :: rest, ext⟩ hm ptLocal mPts)) :
    advRL A H E Lf S m k0 l₀ l₁ rest ext hk0 hm ptLocal mPts r ℓ σ ≤
      found H (advRFinderL A H E Lf S m k0 l₀ l₁ rest ext hk0 hm ptLocal mPts r ℓ σ) :=
  forkE_conflict_le H (plurCL H E Lf ⟨m, k0, l₀ :: l₁ :: rest, ext⟩) (slotOf r ℓ)
    (opRL H E Lf ⟨m, k0, l₀ :: l₁ :: rest, ext⟩ r ℓ) (opRLPair H E Lf ⟨m, k0, l₀ :: l₁ :: rest, ext⟩ r ℓ)
    (fun _ _ _ h => opRL_conflict_collision h)
    (lockTableL A H E Lf S m k0 l₀ l₁ rest ext hk0 hm ptLocal mPts
      (C0starL A H E Lf S ⟨m, k0, l₀ :: l₁ :: rest, ext⟩ hm ptLocal mPts σ.1 σ.2) σ.1) σ.2

omit [Fintype K] in
/-- The probability that one run opens a position twice differently is at most its finder's. -/
theorem selfClash_le_found (A : Arith F K) (H : List UInt8 → D) (E : Merkle.Enc (List F) D)
    (Lf : Merkle.Leaf (List F) Sl D H) (S : Statement) (sch : Schedule) (hm : 13 ≤ S.m) (ptLocal mPts : ℕ)
    (σ : Strategy (tableCL A H E Lf S sch hm ptLocal mPts)) :
    expect (ind (SelfClashL H E Lf sch)) (tableCL A H E Lf S sch hm ptLocal mPts) σ ≤
      found H (selfFinderL A H E Lf S sch hm ptLocal mPts σ) :=
  expect_one_le H _ σ (SelfClashL H E Lf sch) (selfCandsL H E Lf sch) (fun _ h => h.cand)
    fun _ _ hc h => selfCandsL_spec hc h

section Found

variable [Inhabited D] [Inhabited Sl] {A : Arith F K}

theorem rewinding_le_found (H : List UInt8 → D) (E : Merkle.Enc (List F) D) (Lf : Merkle.Leaf (List F) Sl D H)
    (I : PlainTable A) (σ : Strategy (I.game H E Lf)) :
    ∑ r ∈ Finset.range 2, ∑ ℓ ∈ Finset.Icc 1 (I.l₀ :: I.l₁ :: I.rest).length,
        Real.sqrt (2 ^ (lvOf I.sch ℓ).logLen * (lvOf I.sch ℓ).queries *
          advRL A H E Lf I.S I.m I.k0 I.l₀ I.l₁ I.rest I.ext I.hk0 I.hm I.ptLocal I.mPts r ℓ σ) ≤
      ∑ r ∈ Finset.range 2, ∑ ℓ ∈ Finset.Icc 1 (I.l₀ :: I.l₁ :: I.rest).length,
        Real.sqrt (2 ^ (lvOf I.sch ℓ).logLen * (lvOf I.sch ℓ).queries *
          found H (advRFinderL A H E Lf I.S I.m I.k0 I.l₀ I.l₁ I.rest I.ext I.hk0 I.hm I.ptLocal I.mPts r ℓ σ)) :=
  Finset.sum_le_sum fun r _ => Finset.sum_le_sum fun ℓ _ => Real.sqrt_le_sqrt
    (mul_le_mul_of_nonneg_left
      (advR_le_found A H E Lf I.S I.m I.k0 I.l₀ I.l₁ I.rest I.ext I.hk0 I.hm I.ptLocal I.mPts r ℓ σ)
      (by positivity))

/-- The soundness error with every prover term replaced by its finder's collision probability. -/
theorem soundError_le_found (H : List UInt8 → D) (E : Merkle.Enc (List F) D) (Lf : Merkle.Leaf (List F) Sl D H)
    (I : PlainTable A) (σ : Strategy (I.game H E Lf)) :
    I.soundError H E Lf σ ≤
      tableError I.sch (I.S.shape I.mPts) +
          ∑ r ∈ Finset.range 2, ∑ ℓ ∈ Finset.Icc 1 (I.l₀ :: I.l₁ :: I.rest).length,
            Real.sqrt (2 ^ (lvOf I.sch ℓ).logLen * (lvOf I.sch ℓ).queries *
              found H (advRFinderL A H E Lf I.S I.m I.k0 I.l₀ I.l₁ I.rest I.ext I.hk0 I.hm I.ptLocal I.mPts r ℓ σ)) +
          found H (selfFinderL A H E Lf I.S I.sch I.hm I.ptLocal I.mPts σ) +
        Real.sqrt (2 ^ I.l₀.logLen * (2 * I.l₀.queries) *
          found H (adv₀FinderL A H E Lf I.S I.sch I.hm I.ptLocal I.mPts σ)) :=
  add_le_add (add_le_add (add_le_add le_rfl (rewinding_le_found H E Lf I σ))
      (selfClash_le_found A H E Lf I.S _ I.hm I.ptLocal I.mPts σ))
    (Real.sqrt_le_sqrt (mul_le_mul_of_nonneg_left (adv₀_le_found A H E Lf I.S _ I.hm I.ptLocal I.mPts σ)
      (by positivity)))

/-- The knowledge error with every prover term replaced by its finder's collision probability. -/
theorem knowledgeError_le_found (H : List UInt8 → D) (E : Merkle.Enc (List F) D) (Lf : Merkle.Leaf (List F) Sl D H)
    (I : PlainTable A) (σ : Strategy (I.game H E Lf)) (reruns : ℕ) :
    I.knowledgeError H E Lf σ reruns ≤
      tableError I.sch (I.S.shape I.mPts) +
          ∑ r ∈ Finset.range 2, ∑ ℓ ∈ Finset.Icc 1 (I.l₀ :: I.l₁ :: I.rest).length,
            Real.sqrt (2 ^ (lvOf I.sch ℓ).logLen * (lvOf I.sch ℓ).queries *
              found H (advRFinderL A H E Lf I.S I.m I.k0 I.l₀ I.l₁ I.rest I.ext I.hk0 I.hm I.ptLocal I.mPts r ℓ σ)) +
          found H (selfFinderL A H E Lf I.S I.sch I.hm I.ptLocal I.mPts σ) +
        (reruns * found H (adv₀FinderL A H E Lf I.S I.sch I.hm I.ptLocal I.mPts σ) +
          2 ^ I.l₀.logLen / (Real.exp 1 * reruns)) :=
  add_le_add (add_le_add (add_le_add le_rfl (rewinding_le_found H E Lf I σ))
      (selfClash_le_found A H E Lf I.S _ I.hm I.ptLocal I.mPts σ))
    (add_le_add (mul_le_mul_of_nonneg_left (adv₀_le_found A H E Lf I.S _ I.hm I.ptLocal I.mPts σ)
      (Nat.cast_nonneg _)) le_rfl)

end Found

end FlockArgument
