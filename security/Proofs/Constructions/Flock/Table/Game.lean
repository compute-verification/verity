module

public import Proofs.Flock.Soundness.Discharge.Exec.CompiledTableL

/-!
# One compiled Flock table

`FlockTable A` is a statement with its schedule and link layout; `game` is its game compiled under a leaf scheme `Lf`,
and `soundError` and `knowledgeError` are its two errors at a prover. `Lf` binds a row under any salts, and nothing here
assumes that the salts hide.
-/

@[expose] public section

namespace FlockArgument

open FlockSoundness FlockSoundness.Model FlockSoundness.Accounting FlockSoundness.Discharge.Exec Verity Verity.Game

variable {F K : Type} [Field F] [Fintype F] [DecidableEq F] [Field K] [Fintype K] [DecidableEq K]
variable {D Sl : Type}

structure FlockTable (A : Arith F K) where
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

namespace FlockTable

variable {A : Arith F K} (I : FlockTable A)

abbrev sch : Schedule := ⟨I.m, I.k0, I.l₀ :: I.l₁ :: I.rest, I.ext⟩

omit [Fintype F] [DecidableEq F] [Fintype K] [DecidableEq K] in
theorem hk0 : I.l₀.lanes = I.k0 := (fast100_shape I.S.m _ I.hsch).2.1

/-- The table's game, compiled under the leaf scheme `Lf`. -/
noncomputable abbrev game (H : List UInt8 → D) (E : Merkle.Enc (List F) D) (Lf : Merkle.Leaf (List F) Sl D H) :
    Game (OutCL F D Sl) :=
  tableCL A H E Lf I.S I.sch I.hm I.ptLocal I.mPts

variable [Inhabited D]

/-- `ε_c⁻` at a prover: the oracle error, a rewinding term for each repetition and level (two runs open a position
differently), and the probability that one run opens a position twice differently. -/
noncomputable abbrev epsMinus (H : List UInt8 → D) (E : Merkle.Enc (List F) D) (Lf : Merkle.Leaf (List F) Sl D H)
    (σ : Strategy (I.game H E Lf)) : ℝ :=
  epsCminusL A H E Lf I.S I.m I.k0 I.l₀ I.l₁ I.rest I.ext I.hk0 I.hm I.ptLocal I.mPts σ

/-- The soundness error at a prover: `ε_c⁻ + √(2^logLen₀·2q₀·adv₀)`. -/
noncomputable def soundError (H : List UInt8 → D) (E : Merkle.Enc (List F) D) (Lf : Merkle.Leaf (List F) Sl D H)
    (σ : Strategy (I.game H E Lf)) : ℝ :=
  I.epsMinus H E Lf σ +
    Real.sqrt (2 ^ I.l₀.logLen * (2 * I.l₀.queries) * adv₀L A H E Lf I.S I.sch I.hm I.ptLocal I.mPts σ)

/-- The knowledge error at a prover and `reruns` reruns `K`: `ε_c⁻ + K·adv₀ + 2^logLen₀/(e·K)`. -/
noncomputable def knowledgeError (H : List UInt8 → D) (E : Merkle.Enc (List F) D) (Lf : Merkle.Leaf (List F) Sl D H)
    (σ : Strategy (I.game H E Lf)) (reruns : ℕ) : ℝ :=
  I.epsMinus H E Lf σ +
    (reruns * adv₀L A H E Lf I.S I.sch I.hm I.ptLocal I.mPts σ + 2 ^ I.l₀.logLen / (Real.exp 1 * reruns))

theorem epsMinus_nonneg (H : List UInt8 → D) (E : Merkle.Enc (List F) D) (Lf : Merkle.Leaf (List F) Sl D H)
    (σ : Strategy (I.game H E Lf)) : 0 ≤ I.epsMinus H E Lf σ :=
  add_nonneg (add_nonneg (tableError_nonneg _ _)
    (Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => Real.sqrt_nonneg _))
    (expect_nonneg (ind_nonneg _) _ _)

end FlockTable

end FlockArgument
