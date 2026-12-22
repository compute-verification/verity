import Proofs.Flock.Soundness.Discharge.Exec.CompiledTableL
import Proofs.Flock.Soundness.Discharge.Exec.StrictCRL
import Proofs.Flock.Chain.Collisions

/-!
# One compiled plain Flock table under a leaf scheme

`PlainTable.game` hashes a row to its leaf with no salt. The verifier's tag set `Tags.circuit` opens rows under
`hm96-sha512/v1` salts, which is the game `tableCL` at the leaf scheme `Refine.leaf512`. This module states the
table's soundness at `tableCL` for any leaf scheme `Lf` (`Merkle.Leaf`): a leaf scheme binds
a row under any salts, so no theorem here reads a hiding property of the salts.

* `PlainTable.gameL`, `soundErrorL`: the game and its soundness error at a prover `σ`,

  `ε_sound(σ) = tableError + √(2^{logLen₀}·2q₀·adv₀L(σ)) + Σ_{r<2} Σ_{ℓ=1}^{levels} √(2^{logLen_ℓ}·q_ℓ·advRL(σ,r,ℓ)) + Pr_σ[SelfClashL]`,

* `soundL`: a statement no witness satisfies is accepted with probability at most `ε_sound(σ)`.
* `adv₀L_le_found`, `advRL_le_found`, `selfClashL_le_found`: each prover term is at most the probability that its
  finder (`adv₀FinderL`, `advRFinderL`, `selfFinderL`) outputs a collision of `H`; `soundErrorL_le_found` is the
  error over the finders.
-/

set_option autoImplicit false

namespace FlockChain

open FlockSoundness FlockSoundness.Model FlockSoundness.Accounting FlockSoundness.StrictCR
open FlockSoundness.Discharge.Exec Verity Verity.Game

variable {F K : Type} [Field F] [Fintype F] [DecidableEq F] [Field K] [Fintype K] [DecidableEq K]
variable {D Sl : Type}

namespace PlainTable

variable {A : Arith F K} (I : PlainTable A)

/-- The table's compiled game under the leaf scheme `Lf`. -/
noncomputable abbrev gameL (H : List UInt8 → D) (E : Merkle.Enc (List F) D) (Lf : Merkle.Leaf (List F) Sl D H) :
    Game (OutCL F D Sl) :=
  tableCL A H E Lf I.S I.sch I.hm I.ptLocal I.mPts

variable [Inhabited D]

/-- **The soundness error** at a prover, under `Lf` (`table_sound_compiledL`). -/
noncomputable def soundErrorL (H : List UInt8 → D) (E : Merkle.Enc (List F) D) (Lf : Merkle.Leaf (List F) Sl D H)
    (σ : Strategy (I.gameL H E Lf)) : ℝ :=
  tableError I.sch (I.S.shape I.mPts) +
    Real.sqrt (2 ^ I.l₀.logLen * (2 * I.l₀.queries) * adv₀L A H E Lf I.S I.sch I.hm I.ptLocal I.mPts σ) +
    ∑ r ∈ Finset.range 2, ∑ ℓ ∈ Finset.Icc 1 (I.l₀ :: I.l₁ :: I.rest).length,
      Real.sqrt (2 ^ (lvOf I.sch ℓ).logLen * (lvOf I.sch ℓ).queries *
        advRL A H E Lf I.S I.m I.k0 I.l₀ I.l₁ I.rest I.ext I.hk0 I.hm I.ptLocal I.mPts r ℓ σ) +
    expect (ind (SelfClashL H E Lf I.sch)) (I.gameL H E Lf) σ

end PlainTable

/-! ## Soundness -/

section Sound

variable [Inhabited D]

open Classical in
/-- **Ordinary soundness of one plain Flock table under a leaf scheme**, at a fixed statement: a prover `σ` makes the
verifier accept a statement no witness satisfies with probability at most `ε_sound(σ)`. -/
theorem soundL {A : Arith F K} (hA : A.Correct) (H : List UInt8 → D) (E : Merkle.Enc (List F) D)
    (Lf : Merkle.Leaf (List F) Sl D H) (I : PlainTable A) (σ : Strategy (I.gameL H E Lf))
    (hno : ∀ z : Witness I.S.m, ¬ I.S.Satisfies z) :
    expect (ind fun out : OutCL F D Sl => out.accepted = true) (I.gameL H E Lf) σ ≤ I.soundErrorL H E Lf σ :=
  (expect_mono (fun _ => ind_le_ind (q := fun out : OutCL F D Sl => out.accepted = true ∧
    ¬ Committed A I.S I.sch (C0starL A H E Lf I.S I.sch I.hm I.ptLocal I.mPts σ.1 σ.2))
    fun h => ⟨h, fun hc => hc.elim fun _ hM => hno _ hM.2⟩) _ σ).trans
    (table_sound_compiledL A hA H E Lf I.S I.m I.k0 I.l₀ I.l₁ I.rest I.ext I.hsch I.hm I.ptLocal I.mPts I.hlay σ)

end Sound

/-! ## The prover's error terms as collision finders -/

omit [Fintype K] in
/-- **`adv₀L` is at most its finder's collision probability.** -/
theorem adv₀L_le_found (A : Arith F K) (H : List UInt8 → D) (E : Merkle.Enc (List F) D)
    (Lf : Merkle.Leaf (List F) Sl D H) (S : Statement) (sch : Schedule) (hm : 13 ≤ S.m) (ptLocal mPts : ℕ)
    (σ : Strategy (tableCL A H E Lf S sch hm ptLocal mPts)) :
    adv₀L A H E Lf S sch hm ptLocal mPts σ ≤ found H (adv₀FinderL A H E Lf S sch hm ptLocal mPts σ) :=
  expect₂_conflict_le H (tableCmpL A H E Lf S sch hm ptLocal mPts σ.1) σ.2 (op₀L H E Lf sch σ.1)
    (op₀LPair H E Lf sch σ.1) fun _ _ h => op₀L_conflict_collision h

/-- **`advRL` is at most its finder's collision probability**, at every rep and level. -/
theorem advRL_le_found [Inhabited D] [Inhabited Sl] (A : Arith F K) (H : List UInt8 → D)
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
theorem selfClashL_le_found (A : Arith F K) (H : List UInt8 → D) (E : Merkle.Enc (List F) D)
    (Lf : Merkle.Leaf (List F) Sl D H) (S : Statement) (sch : Schedule) (hm : 13 ≤ S.m) (ptLocal mPts : ℕ)
    (σ : Strategy (tableCL A H E Lf S sch hm ptLocal mPts)) :
    expect (ind (SelfClashL H E Lf sch)) (tableCL A H E Lf S sch hm ptLocal mPts) σ ≤
      found H (selfFinderL A H E Lf S sch hm ptLocal mPts σ) :=
  expect_one_le H _ σ (SelfClashL H E Lf sch) (selfCandsL H E Lf sch) (fun _ h => h.cand)
    fun _ _ hc h => selfCandsL_spec hc h

section Found

variable [Inhabited D] [Inhabited Sl] {A : Arith F K}

/-- The rewinding terms of every rep and level over `advRL`'s finders. -/
theorem rewindingL_le_found (H : List UInt8 → D) (E : Merkle.Enc (List F) D) (Lf : Merkle.Leaf (List F) Sl D H)
    (I : PlainTable A) (σ : Strategy (I.gameL H E Lf)) :
    ∑ r ∈ Finset.range 2, ∑ ℓ ∈ Finset.Icc 1 (I.l₀ :: I.l₁ :: I.rest).length,
        Real.sqrt (2 ^ (lvOf I.sch ℓ).logLen * (lvOf I.sch ℓ).queries *
          advRL A H E Lf I.S I.m I.k0 I.l₀ I.l₁ I.rest I.ext I.hk0 I.hm I.ptLocal I.mPts r ℓ σ) ≤
      ∑ r ∈ Finset.range 2, ∑ ℓ ∈ Finset.Icc 1 (I.l₀ :: I.l₁ :: I.rest).length,
        Real.sqrt (2 ^ (lvOf I.sch ℓ).logLen * (lvOf I.sch ℓ).queries *
          found H (advRFinderL A H E Lf I.S I.m I.k0 I.l₀ I.l₁ I.rest I.ext I.hk0 I.hm I.ptLocal I.mPts r ℓ σ)) :=
  Finset.sum_le_sum fun r _ => Finset.sum_le_sum fun ℓ _ => Real.sqrt_le_sqrt
    (mul_le_mul_of_nonneg_left
      (advRL_le_found A H E Lf I.S I.m I.k0 I.l₀ I.l₁ I.rest I.ext I.hk0 I.hm I.ptLocal I.mPts r ℓ σ)
      (by positivity))

/-- **The soundness error over the finders**: the oracle term, the level-0 rewinding term at `adv₀L`'s finder, a
rewinding term for each rep and level at `advRL`'s finder, and the self-clash finder. -/
theorem soundErrorL_le_found (H : List UInt8 → D) (E : Merkle.Enc (List F) D) (Lf : Merkle.Leaf (List F) Sl D H)
    (I : PlainTable A) (σ : Strategy (I.gameL H E Lf)) :
    I.soundErrorL H E Lf σ ≤
      tableError I.sch (I.S.shape I.mPts) +
        Real.sqrt (2 ^ I.l₀.logLen * (2 * I.l₀.queries) *
          found H (adv₀FinderL A H E Lf I.S I.sch I.hm I.ptLocal I.mPts σ)) +
        ∑ r ∈ Finset.range 2, ∑ ℓ ∈ Finset.Icc 1 (I.l₀ :: I.l₁ :: I.rest).length,
          Real.sqrt (2 ^ (lvOf I.sch ℓ).logLen * (lvOf I.sch ℓ).queries *
            found H (advRFinderL A H E Lf I.S I.m I.k0 I.l₀ I.l₁ I.rest I.ext I.hk0 I.hm I.ptLocal I.mPts r ℓ σ)) +
        found H (selfFinderL A H E Lf I.S I.sch I.hm I.ptLocal I.mPts σ) :=
  add_le_add (add_le_add (add_le_add le_rfl (Real.sqrt_le_sqrt (mul_le_mul_of_nonneg_left
      (adv₀L_le_found A H E Lf I.S _ I.hm I.ptLocal I.mPts σ) (by positivity))))
    (rewindingL_le_found H E Lf I σ)) (selfClashL_le_found A H E Lf I.S _ I.hm I.ptLocal I.mPts σ)

end Found

end FlockChain
