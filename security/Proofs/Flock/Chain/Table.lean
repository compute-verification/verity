import Proofs.Flock.Soundness.Knowledge
import Proofs.Flock.Chain.Coins

/-!
# One compiled plain Flock table

`PlainTable A` holds what every theorem of this chain takes of one table: its statement, its schedule at
`fast100`, and its link layout. `game` is its compiled game (`tableC`, unsalted leaves `H(encode row)`), and
`soundError` and `knowledgeError` its two errors at a prover `σ`:

`ε_sound(σ) = tableError + √(2^{logLen₀}·2q₀·adv₀(σ)) + Σ_{r<2} Σ_{ℓ=1}^{levels} √(2^{logLen_ℓ}·q_ℓ·advR(σ,r,ℓ)) + Pr_σ[SelfClash]`,

`ε_know(σ, K) = ε_c⁻(σ) + K·adv₀(σ) + 2^{logLen₀}/(e·K)`,

where `ε_c⁻` is `ε_sound` without its level-0 rewinding term. `tableError` is the oracle-level error, fixed
by the schedule and the statement's shape; `adv₀` and `advR` are the probabilities that two runs of `σ` open
one position of a level differently, and `SelfClash` is one run opening one position twice differently
(`Collisions.lean` bounds each by a collision finder).
-/

set_option autoImplicit false

namespace FlockChain

open FlockSoundness FlockSoundness.Model FlockSoundness.Accounting Verity Verity.Game

variable {F K : Type} [Field F] [Fintype F] [DecidableEq F] [Field K] [Fintype K] [DecidableEq K]
variable {D : Type}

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

/-- The table's compiled game. -/
noncomputable abbrev game (H : List UInt8 → D) (E : Merkle.Enc (List F) D) : Game (OutC F D) :=
  tableC A H E I.S I.sch I.hm I.ptLocal I.mPts

variable [Inhabited D]

/-- **The soundness error** at a prover (`table_sound_compiled`). -/
noncomputable def soundError (H : List UInt8 → D) (E : Merkle.Enc (List F) D) (σ : Strategy (I.game H E)) : ℝ :=
  tableError I.sch (I.S.shape I.mPts) +
    Real.sqrt (2 ^ I.l₀.logLen * (2 * I.l₀.queries) * adv₀ A H E I.S I.sch I.hm I.ptLocal I.mPts σ) +
    ∑ r ∈ Finset.range 2, ∑ ℓ ∈ Finset.Icc 1 (I.l₀ :: I.l₁ :: I.rest).length,
      Real.sqrt (2 ^ (lvOf I.sch ℓ).logLen * (lvOf I.sch ℓ).queries *
        advR A H E I.S I.m I.k0 I.l₀ I.l₁ I.rest I.ext I.hk0 I.hm I.ptLocal I.mPts r ℓ σ) +
    expect (ind (SelfClash H E I.sch)) (I.game H E) σ

/-- **The knowledge error** at a prover and `K` reruns (`table_knowledge_sound_joint_tight`). -/
noncomputable def knowledgeError (H : List UInt8 → D) (E : Merkle.Enc (List F) D) (σ : Strategy (I.game H E))
    (reruns : ℕ) : ℝ :=
  epsCminus A H E I.S I.m I.k0 I.l₀ I.l₁ I.rest I.ext I.hk0 I.hm I.ptLocal I.mPts σ +
    (reruns * adv₀ A H E I.S I.sch I.hm I.ptLocal I.mPts σ + 2 ^ I.l₀.logLen / (Real.exp 1 * reruns))

end PlainTable

end FlockChain
