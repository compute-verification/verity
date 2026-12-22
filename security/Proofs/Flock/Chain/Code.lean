import Proofs.Flock.Chain.Sound
import Definitions.Core.Uniform

/-!
# From the table game to the verifier that runs

The theorems of this chain are about one table's compiled game `tableC`. The verifier that runs is
`Flock.verify spec tabs record proofs` (`verity/protocols/proof/flock/verifier/Flock/Verify.lean`), on a
session the prover writes against live coins. That the two agree is not proved. `CodeRefines` names what is
missing at one prover, as an inequality any coupling of the two runs gives, and `code_sound` continues
downstream from it.

* **The code's run** is any finite uniform experiment `Ω` (the live coins of Core's rounds around
  `Flock.verify`) with its verdict `acc` (`Flock.verify … = .ok ()` on the session the prover wrote at
  those coins) and the event `bad` on which the coupling fails.
* **`CodeRefines acc bad σ`**: the code accepts no more often than the table game's strategy `σ`, up to
  `bad`. A proof of it builds `σ` from the code's prover, reads the code's coins as the game's (the
  points, both reps' rounds), and shows the game accepts wherever the code does, outside `bad`.

What such a proof must cross, from the definitions as they stand:
1. Statement: `tableC` reads a block R1CS (`Model.Statement`); the code reads `Setup`s parsed from the
   session's statement bytes. The parse to a `Model.Statement` and its `Layout` are the caller's.
2. Leaves: `tableC` verifies paths from the unsalted leaf `H(encode row)`; a statement with `hm96Rows`
   commits rows under `hm96-sha512/v1` leaves (`tableCL`), and only the `flock-leaf/sha512-unsalted`
   form of the scope (hidden outputs, no `--zk`) matches `tableC`.
3. Coins: the game draws field elements per round; the code reads `Coin = Fin 65536 → F128` per round from
   the challenger, so the coupling needs the map from a round's coin to the game's draw to be uniform.
4. Messages: the game's prover sends a cap, its reps' rounds (in any interleaving) and every opening
   in one final message; the code reads them from the record and the proof files, so `σ` decodes them.
-/

set_option autoImplicit false

namespace FlockChain

open FlockSoundness FlockSoundness.Model FlockSoundness.Accounting Verity Verity.Game Spot.Sampling

variable {F K : Type} [Field F] [Fintype F] [DecidableEq F] [Field K] [Fintype K] [DecidableEq K]
variable {D : Type} [Inhabited D]
variable {C : Boolean.Circuit} {n : ℕ} {Blind : Type} {width : ℕ}

/-- **The code refines the table game at one prover**: the code's verdict `acc` on uniform coins `Ω` holds no
more often than the strategy `σ` of the game `g` accepts, up to the code's event `bad`. -/
def CodeRefines {Ω : Type} [Fintype Ω] (acc bad : Ω → Prop) (g : Game (OutC F D)) (σ : Strategy g) : Prop :=
  Claims.Pr acc ≤ expect (ind fun out : OutC F D => out.accepted = true) g σ + Claims.Pr bad

open Classical in
/-- **Soundness at the code, from the refinement.** If the code refines the table game at a strategy `σ`, the
code accepts a circuit statement with no witness with probability at most `ε_sound(σ) + Pr[bad]`. -/
theorem code_sound (A : Arith F K) (hA : A.Correct) (H : List UInt8 → D) (E : Merkle.Enc (List F) D)
    (S : Statement) (m k0 : ℕ) (l₀ l₁ : Level) (rest : List Level) (ext : ℕ)
    (hsch : fast100 S.m = some ⟨m, k0, l₀ :: l₁ :: rest, ext⟩) (hm : 13 ≤ S.m) (ptLocal mPts : ℕ)
    (hlay : S.LinkLayout ptLocal mPts) {P : Partition C n} (L : Layout S P) (Q : PortGates C Blind width)
    (commit : Security.Commitment Blind width) (hC : CommitComputed Q commit) (hpub : Published L Q)
    (hout : ∀ i k, Q.digest i k ∈ C.outputs)
    {Ω : Type} [Fintype Ω] (acc bad : Ω → Prop)
    (σ : Strategy (tableC A H E S ⟨m, k0, l₀ :: l₁ :: rest, ext⟩ hm ptLocal mPts))
    (hRef : CodeRefines acc bad _ σ) :
    Security.Sound acc (fun _ => statement Q commit) (fun s => ¬∃ w, s.Holds BoolOp.eval w)
      (fun ev => Claims.Pr ev ≤
        soundError A H E S m k0 l₀ l₁ rest ext (fast100_shape S.m _ hsch).2.1 hm ptLocal mPts σ + Claims.Pr bad) := by
  show Claims.Pr (fun ω => acc ω ∧ ¬∃ w, (statement Q commit).Holds BoolOp.eval w) ≤ _
  by_cases hno : ∃ w, (statement Q commit).Holds BoolOp.eval w
  · have h0 : Claims.Pr (fun ω => acc ω ∧ ¬∃ w, (statement Q commit).Holds BoolOp.eval w) = 0 := by
      simp [Claims.Pr, Claims.prUniform, hno]
    rw [h0]
    have h1 := hRef
    unfold CodeRefines at h1
    have hs := sound A hA H E S m k0 l₀ l₁ rest ext hsch hm ptLocal mPts hlay L Q commit hC hpub hout σ
    have hnn : 0 ≤ Claims.Pr bad := by
      unfold Claims.Pr Claims.prUniform; positivity
    have hm0 : 0 ≤ mean (fun t : Tape (tableC A H E S ⟨m, k0, l₀ :: l₁ :: rest, ext⟩ hm ptLocal mPts) σ =>
        ind (fun c : Coins (tableC A H E S ⟨m, k0, l₀ :: l₁ :: rest, ext⟩ hm ptLocal mPts) =>
          (play _ σ c).accepted = true ∧ ¬∃ w, (statement Q commit).Holds BoolOp.eval w) (embed _ σ t)) := by
      unfold mean ind
      positivity
    exact add_nonneg (hm0.trans hs) hnn
  · have hs := sound A hA H E S m k0 l₀ l₁ rest ext hsch hm ptLocal mPts hlay L Q commit hC hpub hout σ
    simp only [Security.Sound, hno, not_false_eq_true, and_true] at hs ⊢
    refine hRef.trans (add_le_add ?_ le_rfl)
    refine le_of_eq_of_le ?_ hs
    rw [expect_eq_mean]
    refine mean_congr fun t => ?_
    rw [← play_embed]
    rfl

end FlockChain
