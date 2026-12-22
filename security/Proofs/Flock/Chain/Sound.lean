import Proofs.Flock.Soundness.CompiledSound
import Proofs.Flock.Chain.Coins

/-!
# Ordinary soundness of one plain Flock table

At one table's compiled game (`tableC`), one statement and one strategy `σ`: if no witness satisfies the
statement, the verifier accepts with probability at most the compiled table theorem's error
(`table_sound_compiled`):

`ε_sound(σ) = tableError + √(2^{logLen₀}·2q₀·adv₀(σ)) + Σ_{r<2} Σ_{ℓ=1}^{levels} √(2^{logLen_ℓ}·q_ℓ·advR(σ,r,ℓ)) + Pr_σ[SelfClash]`.

`tableError` is the oracle-level error (sumcheck, zerocheck, lincheck, ring switching, Ligerito, link
points), fixed by the schedule and the statement's shape. The square-root terms are the rewinding terms
of the compilation at the level-0 cap and at every later level's cap; `adv₀` and `advR` are the
probabilities that two runs of `σ` open one position of that level differently, and `SelfClash` is one
run opening one position twice differently (`Collisions.lean` bounds each by a collision finder).
-/

set_option autoImplicit false

namespace FlockChain

open FlockSoundness FlockSoundness.Model FlockSoundness.Accounting Verity Verity.Game

variable {F K : Type} [Field F] [Fintype F] [DecidableEq F] [Field K] [Fintype K] [DecidableEq K]
variable {D : Type} [Inhabited D]

/-- The compiled table's soundness error at a strategy (`table_sound_compiled`). -/
noncomputable def soundError (A : Arith F K) (H : List UInt8 → D) (E : Merkle.Enc (List F) D) (S : Statement)
    (m k0 : ℕ) (l₀ l₁ : Level) (rest : List Level) (ext : ℕ) (hk0 : l₀.lanes = k0) (hm : 13 ≤ S.m)
    (ptLocal mPts : ℕ) (σ : Strategy (tableC A H E S ⟨m, k0, l₀ :: l₁ :: rest, ext⟩ hm ptLocal mPts)) : ℝ :=
  tableError ⟨m, k0, l₀ :: l₁ :: rest, ext⟩ (S.shape mPts) +
    Real.sqrt (2 ^ l₀.logLen * (2 * l₀.queries) * adv₀ A H E S ⟨m, k0, l₀ :: l₁ :: rest, ext⟩ hm ptLocal mPts σ) +
    ∑ r ∈ Finset.range 2, ∑ ℓ ∈ Finset.Icc 1 (l₀ :: l₁ :: rest).length,
      Real.sqrt (2 ^ (lvOf ⟨m, k0, l₀ :: l₁ :: rest, ext⟩ ℓ).logLen * (lvOf ⟨m, k0, l₀ :: l₁ :: rest, ext⟩ ℓ).queries *
        advR A H E S m k0 l₀ l₁ rest ext hk0 hm ptLocal mPts r ℓ σ) +
    expect (ind (SelfClash H E ⟨m, k0, l₀ :: l₁ :: rest, ext⟩)) (tableC A H E S ⟨m, k0, l₀ :: l₁ :: rest, ext⟩ hm ptLocal mPts) σ

open Classical in
/-- **Ordinary soundness of one plain Flock table**, at a fixed statement: a prover `σ` makes the verifier
accept a statement no witness satisfies with probability at most `ε_sound(σ)`. -/
theorem sound (A : Arith F K) (hA : A.Correct) (H : List UInt8 → D) (E : Merkle.Enc (List F) D)
    (S : Statement) (m k0 : ℕ) (l₀ l₁ : Level) (rest : List Level) (ext : ℕ)
    (hsch : fast100 S.m = some ⟨m, k0, l₀ :: l₁ :: rest, ext⟩) (hm : 13 ≤ S.m) (ptLocal mPts : ℕ)
    (hlay : S.LinkLayout ptLocal mPts)
    (σ : Strategy (tableC A H E S ⟨m, k0, l₀ :: l₁ :: rest, ext⟩ hm ptLocal mPts))
    (hno : ∀ z : Witness S.m, ¬ S.Satisfies z) :
    expect (ind fun out : OutC F D => out.accepted = true)
        (tableC A H E S ⟨m, k0, l₀ :: l₁ :: rest, ext⟩ hm ptLocal mPts) σ ≤
      soundError A H E S m k0 l₀ l₁ rest ext (fast100_shape S.m _ hsch).2.1 hm ptLocal mPts σ :=
  (expect_mono (fun _ => ind_le_ind (q := fun out : OutC F D => out.accepted = true ∧
    ¬ Committed A S ⟨m, k0, l₀ :: l₁ :: rest, ext⟩
      (C0star A H E S ⟨m, k0, l₀ :: l₁ :: rest, ext⟩ hm ptLocal mPts σ.1 σ.2))
    fun h => ⟨h, fun hc => hc.elim fun _ hM => hno _ hM.2⟩) _ σ).trans
    (table_sound_compiled A hA H E S m k0 l₀ l₁ rest ext hsch hm ptLocal mPts hlay σ)

end FlockChain
