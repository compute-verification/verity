import Proofs.Flock.Soundness.Discharge.Exec.StrictCRL
import Proofs.Flock.Argument.Table.Game

/-!
# The prover's error terms as collision finders

The errors of `sound` and `rerun_sound` depend on the prover `σ` through three quantities: `adv₀L` (two runs open a
level-0 position differently), `advRL` at each rep and level (the same at that cap) and `Pr[SelfClashL]` (one run
opens a position twice differently). Each is at most the probability that a finder built from `σ` outputs a
collision of the Merkle hash `H`, for any leaf scheme: a leaf scheme's `pair` turns two rows with one leaf, under any
salts, into colliding inputs. The finders are the deployed ones (`adv₀FinderL`, `advRFinderL`, `selfFinderL`): games
played by a fixed strategy whose output is a pair of byte strings.

* `found H Fd`: the probability that the finder `Fd` outputs a collision of `H`.
* `adv₀_le_found`, `advR_le_found`, `selfClash_le_found`: the three reductions. None assumes that `H` has
  no collisions.
* `soundError_le_found`, `knowledgeError_le_found`: `PlainTable`'s two errors with every prover term replaced by its
  finder's.
-/

set_option autoImplicit false

namespace FlockArgument

open FlockSoundness FlockSoundness.Model FlockSoundness.Accounting FlockSoundness.StrictCR
open FlockSoundness.Discharge.Exec Verity Verity.Game

variable {F K : Type} [Field F] [Fintype F] [DecidableEq F] [Field K] [Fintype K] [DecidableEq K]
variable {D Sl : Type}

/-- **The probability that a finder outputs a collision of `H`.** -/
noncomputable def found (H : List UInt8 → D) (Fd : Finder Pair) : ℝ := Fd.ev (ind (IsColl H))

omit [Fintype K] in
/-- **`adv₀L` is at most its finder's collision probability.** -/
theorem adv₀_le_found (A : Arith F K) (H : List UInt8 → D) (E : Merkle.Enc (List F) D)
    (Lf : Merkle.Leaf (List F) Sl D H) (S : Statement) (sch : Schedule) (hm : 13 ≤ S.m) (ptLocal mPts : ℕ)
    (σ : Strategy (tableCL A H E Lf S sch hm ptLocal mPts)) :
    adv₀L A H E Lf S sch hm ptLocal mPts σ ≤ found H (adv₀FinderL A H E Lf S sch hm ptLocal mPts σ) :=
  expect₂_conflict_le H (tableCmpL A H E Lf S sch hm ptLocal mPts σ.1) σ.2 (op₀L H E Lf sch σ.1)
    (op₀LPair H E Lf sch σ.1) fun _ _ h => op₀L_conflict_collision h

/-- **`advRL` is at most its finder's collision probability**, at every rep and level. -/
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
/-- **`Pr[SelfClashL]` is at most its finder's collision probability.** -/
theorem selfClash_le_found (A : Arith F K) (H : List UInt8 → D) (E : Merkle.Enc (List F) D)
    (Lf : Merkle.Leaf (List F) Sl D H) (S : Statement) (sch : Schedule) (hm : 13 ≤ S.m) (ptLocal mPts : ℕ)
    (σ : Strategy (tableCL A H E Lf S sch hm ptLocal mPts)) :
    expect (ind (SelfClashL H E Lf sch)) (tableCL A H E Lf S sch hm ptLocal mPts) σ ≤
      found H (selfFinderL A H E Lf S sch hm ptLocal mPts σ) :=
  expect_one_le H _ σ (SelfClashL H E Lf sch) (selfCandsL H E Lf sch) (fun _ h => h.cand)
    fun _ _ hc h => selfCandsL_spec hc h

section Found

variable [Inhabited D] [Inhabited Sl] {A : Arith F K}

/-- The rewinding terms of every rep and level over `advRL`'s finders. -/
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

/-- **The soundness error over the finders**: the oracle term, a rewinding term for each rep and level at `advRL`'s
finder, the self-clash finder, and the level-0 rewinding term at `adv₀L`'s finder. -/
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

/-- **The knowledge error over the finders**: the oracle term, a rewinding term for each rep and level at `advRL`'s
finder, the self-clash finder, `reruns` times `adv₀L`'s finder, and the list term. -/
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
