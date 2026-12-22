import Proofs.Flock.Soundness.CompiledSound
import Proofs.Flock.Chain.Relation
import Proofs.Flock.Chain.Coins
import security.Proofs.Protocols.Embedding
import security.Definitions.Goals

/-!
# Ordinary soundness of one plain Flock table, for the circuit relation

`Verity.Security.Sound` at one table's compiled game (`tableC`) and one strategy `σ`: the run is the
game's coins, `⟨P,V⟩ = 1` is the output's `accepted`, and the prohibited case is a circuit statement with
no witness. Its error is the compiled table theorem's (`table_sound_compiled`):

`ε_sound(σ) = tableError + √(2^{logLen₀}·2q₀·adv₀(σ)) + Σ_{r<2} Σ_{ℓ=1}^{levels} √(2^{logLen_ℓ}·q_ℓ·advR(σ,r,ℓ)) + Pr_σ[SelfClash]`.

`tableError` is the oracle-level error (sumcheck, zerocheck, lincheck, ring switching, Ligerito, link
points), fixed by the schedule and the statement's shape. The square-root terms are the rewinding terms
of the compilation at the level-0 cap and at every later level's cap; `adv₀` and `advR` are the
probabilities that two runs of `σ` open one position of that level differently, each a SHA-512
collision through a Merkle cap. `SelfClash` is one run opening one position twice differently.
-/

set_option autoImplicit false

namespace FlockChain

open FlockSoundness FlockSoundness.Model FlockSoundness.Accounting Verity Verity.Game Spot.Sampling

variable {F K : Type} [Field F] [Fintype F] [DecidableEq F] [Field K] [Fintype K] [DecidableEq K]
variable {D : Type} [Inhabited D]
variable {C : Boolean.Circuit} {n : ℕ} {S : Statement} {Blind : Type} {width : ℕ}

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
/-- **Ordinary soundness of one plain Flock table for the circuit relation.** For every strategy `σ`, over
uniform coins, the verifier accepts a circuit statement that has no witness with probability at most
`ε_sound(σ)`. -/
theorem sound (A : Arith F K) (hA : A.Correct) (H : List UInt8 → D) (E : Merkle.Enc (List F) D)
    (S : Statement) (m k0 : ℕ) (l₀ l₁ : Level) (rest : List Level) (ext : ℕ)
    (hsch : fast100 S.m = some ⟨m, k0, l₀ :: l₁ :: rest, ext⟩) (hm : 13 ≤ S.m) (ptLocal mPts : ℕ)
    (hlay : S.LinkLayout ptLocal mPts) {P : Partition C n} (L : Layout S P) (Q : PortGates C Blind width)
    (commit : Security.Commitment Blind width) (hC : CommitComputed Q commit) (hpub : Published L Q)
    (hout : ∀ i k, Q.digest i k ∈ C.outputs)
    (σ : Strategy (tableC A H E S ⟨m, k0, l₀ :: l₁ :: rest, ext⟩ hm ptLocal mPts)) :
    Security.Sound
      (fun c : Coins (tableC A H E S ⟨m, k0, l₀ :: l₁ :: rest, ext⟩ hm ptLocal mPts) =>
        (play _ σ c).accepted = true)
      (fun _ => statement Q commit)
      (fun s => ¬∃ w, s.Holds BoolOp.eval w)
      (fun ev => mean (fun t : Tape (tableC A H E S ⟨m, k0, l₀ :: l₁ :: rest, ext⟩ hm ptLocal mPts) σ =>
          ind ev (embed _ σ t)) ≤
        soundError A H E S m k0 l₀ l₁ rest ext (fast100_shape S.m _ hsch).2.1 hm ptLocal mPts σ) := by
  have hpt : ∀ t : Tape (tableC A H E S ⟨m, k0, l₀ :: l₁ :: rest, ext⟩ hm ptLocal mPts) σ,
      ind (fun c : Coins (tableC A H E S ⟨m, k0, l₀ :: l₁ :: rest, ext⟩ hm ptLocal mPts) =>
          (play _ σ c).accepted = true ∧ ¬∃ w, (statement Q commit).Holds BoolOp.eval w)
        (embed _ σ t) ≤
      ind (fun out : OutC F D => out.accepted = true ∧
        ¬ Committed A S ⟨m, k0, l₀ :: l₁ :: rest, ext⟩
          (C0star A H E S ⟨m, k0, l₀ :: l₁ :: rest, ext⟩ hm ptLocal mPts σ.1 σ.2)) (Tape.out _ σ t) := by
    intro t
    refine ind_le_ind fun ⟨hacc, hno⟩ => ?_
    rw [play_embed] at hacc
    refine ⟨hacc, fun hcom => hno ?_⟩
    obtain ⟨M, -, -, hM⟩ := holds_of_committed A _ _ L Q commit hC hpub hout hcom
    exact ⟨_, hM⟩
  show mean _ ≤ _
  refine (mean_le hpt).trans (le_of_eq_of_le ?_ (table_sound_compiled A hA H E S m k0 l₀ l₁ rest ext hsch hm
    ptLocal mPts hlay σ))
  rw [expect_eq_mean]

open Classical in
/-- **Ordinary soundness for a statement read inside the lowered one**: the verifier accepts while the
caller's statement `s` has no witness with probability at most `ε_sound(σ)`. -/
theorem sound_embedded (A : Arith F K) (hA : A.Correct) (H : List UInt8 → D) (E : Merkle.Enc (List F) D)
    (S : Statement) (m k0 : ℕ) (l₀ l₁ : Level) (rest : List Level) (ext : ℕ)
    (hsch : fast100 S.m = some ⟨m, k0, l₀ :: l₁ :: rest, ext⟩) (hm : 13 ≤ S.m) (ptLocal mPts : ℕ)
    (hlay : S.LinkLayout ptLocal mPts) {P : Partition C n} (L : Layout S P) (Q : PortGates C Blind width)
    (commit : Security.Commitment Blind width) (hC : CommitComputed Q commit) (hpub : Published L Q)
    (hout : ∀ i k, Q.digest i k ∈ C.outputs)
    {Op : ℕ → Type} {Dc : CircuitDescription Op} (eval : ∀ {n}, Op n → Bits n → Bool)
    (s : Security.CircuitStatement Dc commit) (e : Security.Embedding s (statement Q commit) eval BoolOp.eval)
    (σ : Strategy (tableC A H E S ⟨m, k0, l₀ :: l₁ :: rest, ext⟩ hm ptLocal mPts)) :
    Security.Sound
      (fun c : Coins (tableC A H E S ⟨m, k0, l₀ :: l₁ :: rest, ext⟩ hm ptLocal mPts) =>
        (play _ σ c).accepted = true)
      (fun _ => s)
      (fun s => ¬∃ w, s.Holds eval w)
      (fun ev => mean (fun t : Tape (tableC A H E S ⟨m, k0, l₀ :: l₁ :: rest, ext⟩ hm ptLocal mPts) σ =>
          ind ev (embed _ σ t)) ≤
        soundError A H E S m k0 l₀ l₁ rest ext (fast100_shape S.m _ hsch).2.1 hm ptLocal mPts σ) := by
  show mean _ ≤ _
  refine (mean_le fun t => ind_le_ind (q := fun c => (play _ σ c).accepted = true ∧
    ¬∃ w, (statement Q commit).Holds BoolOp.eval w) fun h => ⟨h.1, e.no_witness h.2⟩).trans ?_
  exact sound A hA H E S m k0 l₀ l₁ rest ext hsch hm ptLocal mPts hlay L Q commit hC hpub hout σ

end FlockChain
