import Proofs.Flock.Soundness.Discharge.Exec.CompiledTableL
import Proofs.Flock.Chain.Coins

/-!
# One compiled plain Flock table

`PlainTable A` holds what every theorem of this chain takes of one table: its statement, its schedule at
`fast100`, and its link layout. `game` is its compiled game under a leaf scheme `Lf` (`tableCL`): the prover opens
each sampled row with a salt, and a path verifies from the row's leaf under that salt. `soundError` and
`knowledgeError` are its two errors at a prover `σ`:

`ε_sound(σ) = ε_c⁻(σ) + √(2^{logLen₀}·2q₀·adv₀(σ))`,

`ε_know(σ, K) = ε_c⁻(σ) + K·adv₀(σ) + 2^{logLen₀}/(e·K)`,

`ε_c⁻(σ) = tableError + Σ_{r<2} Σ_{ℓ=1}^{levels} √(2^{logLen_ℓ}·q_ℓ·advR(σ,r,ℓ)) + Pr_σ[SelfClash]` (`epsCminusL`).

`tableError` is the oracle-level error, fixed by the schedule and the statement's shape; `adv₀` and `advR`
(`adv₀L`, `advRL`) are the probabilities that two runs of `σ` open one position of a level to different rows, and
`SelfClash` (`SelfClashL`) is one run opening one position twice differently (`Collisions.lean` bounds each by a
collision finder).

**The leaf scheme.** Every statement of the chain holds for any `Lf : Merkle.Leaf`, which binds a row under any
salts; none reads a hiding property of the salts. `Refine.leaf512` is `hm96-sha512/v1`, the leaves of the tag set
`Tags.circuit`. `Merkle.Leaf.plain` (no salt) and `Refine.leafPlain` (the executable's `flock-leaf/sha512-unsalted`,
which ignores its salt) are the unsalted leaf `H(encode row)`.
-/

set_option autoImplicit false

namespace FlockChain

open FlockSoundness FlockSoundness.Model FlockSoundness.Accounting FlockSoundness.Discharge.Exec Verity Verity.Game

variable {F K : Type} [Field F] [Fintype F] [DecidableEq F] [Field K] [Fintype K] [DecidableEq K]
variable {D Sl : Type}

/-- **One plain Flock table**: its statement, its schedule and its link layout. -/
structure PlainTable (A : Arith F K) where
  S : Statement
  m : ℕ
  k0 : ℕ
  l₀ : Level
  l₁ : Level
  rest : List Level
  ext : ℕ
  hsch : fast100 S.m = some ⟨m, k0, l₀ :: l₁ :: rest, ext⟩
  hm : 13 ≤ S.m
  ptLocal : ℕ
  mPts : ℕ
  hlay : S.LinkLayout ptLocal mPts

namespace PlainTable

variable {A : Arith F K} (I : PlainTable A)

/-- The table's schedule. -/
abbrev sch : Schedule := ⟨I.m, I.k0, I.l₀ :: I.l₁ :: I.rest, I.ext⟩

omit [Fintype F] [DecidableEq F] [Fintype K] [DecidableEq K] in
theorem hk0 : I.l₀.lanes = I.k0 := (fast100_shape I.S.m _ I.hsch).2.1

/-- The table's compiled game under the leaf scheme `Lf`. -/
noncomputable abbrev game (H : List UInt8 → D) (E : Merkle.Enc (List F) D) (Lf : Merkle.Leaf (List F) Sl D H) :
    Game (OutCL F D Sl) :=
  tableCL A H E Lf I.S I.sch I.hm I.ptLocal I.mPts

variable [Inhabited D]

/-- **`ε_c⁻`** at a prover: the oracle error, the rewinding terms of every rep and level, and the self-clash. -/
noncomputable abbrev epsMinus (H : List UInt8 → D) (E : Merkle.Enc (List F) D) (Lf : Merkle.Leaf (List F) Sl D H)
    (σ : Strategy (I.game H E Lf)) : ℝ :=
  epsCminusL A H E Lf I.S I.m I.k0 I.l₀ I.l₁ I.rest I.ext I.hk0 I.hm I.ptLocal I.mPts σ

/-- **The soundness error** at a prover (`sound`). -/
noncomputable def soundError (H : List UInt8 → D) (E : Merkle.Enc (List F) D) (Lf : Merkle.Leaf (List F) Sl D H)
    (σ : Strategy (I.game H E Lf)) : ℝ :=
  I.epsMinus H E Lf σ +
    Real.sqrt (2 ^ I.l₀.logLen * (2 * I.l₀.queries) * adv₀L A H E Lf I.S I.sch I.hm I.ptLocal I.mPts σ)

/-- **The knowledge error** at a prover and `reruns` reruns (`knowledge_sound_joint`). -/
noncomputable def knowledgeError (H : List UInt8 → D) (E : Merkle.Enc (List F) D) (Lf : Merkle.Leaf (List F) Sl D H)
    (σ : Strategy (I.game H E Lf)) (reruns : ℕ) : ℝ :=
  I.epsMinus H E Lf σ +
    (reruns * adv₀L A H E Lf I.S I.sch I.hm I.ptLocal I.mPts σ + 2 ^ I.l₀.logLen / (Real.exp 1 * reruns))

theorem epsMinus_nonneg (H : List UInt8 → D) (E : Merkle.Enc (List F) D) (Lf : Merkle.Leaf (List F) Sl D H)
    (σ : Strategy (I.game H E Lf)) : 0 ≤ I.epsMinus H E Lf σ :=
  add_nonneg (add_nonneg (tableError_nonneg _ _)
    (Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => Real.sqrt_nonneg _))
    (expect_nonneg (ind_nonneg _) _ _)

end PlainTable

end FlockChain
