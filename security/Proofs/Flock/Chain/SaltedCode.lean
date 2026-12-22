import Proofs.Flock.Chain.Salted
import Proofs.Flock.Soundness.Discharge.Exec.Live

/-!
# From the salted table game to the verifier that runs

`live_sound` (`Code.lean`) is about the unsalted game. A statement under `hm96-sha512/v1` leaves (`Tags.circuit`) is
checked against salted leaves, the game `tableCL` at `Refine.leaf512`.

* **`live_soundL`**: against any live prover of `Refine.liveTable`, the code's verdict `pL` holds on a table statement
  no witness satisfies with probability at most `ε_sound` (`PlainTable.soundErrorL`) of the simulated prover of the
  salted game, for any leaf scheme `Lf`, given `Refine.Decodes` at the salted table's output (`tableOutL`): on every
  outcome the code accepts, each rep's game runs on the tape decoded from its stream and its proof file, and the
  salted game's verdict holds on those runs with the openings and salts the proof files decode to.
-/

set_option autoImplicit false

namespace FlockChain

open FlockSoundness FlockSoundness.Model FlockSoundness.Accounting FlockSoundness.Refine
open FlockSoundness.Discharge.Exec Verity Verity.Game

local notation "𝔽" => FlockLevel3.GF128

variable {K : Type} [Field K] [Fintype K] [DecidableEq K] {D Sl : Type} [Inhabited D] [Inhabited Sl]

open Classical in
/-- **Soundness at the code, under a leaf scheme.** Against any live prover `Pr`, the code's verdict `pL` holds on a
table statement no witness satisfies with probability at most `ε_sound` of the simulated prover of the salted game. -/
theorem live_soundL {A : Arith 𝔽 K} (hA : A.Correct) (H : List UInt8 → D) (E : Merkle.Enc (List 𝔽) D)
    (Lf : Merkle.Leaf (List 𝔽) Sl D H) (I : PlainTable A) (pL : LiveOut I.mPts → Prop)
    (opn : Array ByteArray → Opens 𝔽 D × Salts Sl) (dg : ByteArray → ByteArray)
    (dec : ℕ → ByteArray → List FlockSoundness.Game.Msg) (one : ℕ → Bool)
    (fin : Fin 2 → Array ByteArray → List FlockSoundness.Game.Msg) (capOf : ByteArray → Cap D) (N : ℕ)
    (hdec : Decodes (tableOutL H E Lf) pL (·.accepted = true) opn dec one fin capOf
      (fun pts (r : Fin 2) => repC (D := D) A r.val I.S I.sch I.hm (extraClaims I.S I.ptLocal I.mPts pts)))
    (Pr : Strategy (liveTable dg I.mPts N)) (hno : ∀ z : Witness I.S.m, ¬ I.S.Satisfies z) :
    (prob pL (liveTable dg I.mPts N) Pr).toReal ≤
      I.soundErrorL H E Lf ((simTable (tableOutL H E Lf) pL (·.accepted = true) opn dg dec one fin capOf N _
        (fun _ _ => allInh_repC A _ I.S _ I.hm _) hdec).strategy Pr) := by
  have hle := live_le (tableOutL H E Lf) pL (·.accepted = true) opn dg dec one fin capOf N _
    (fun _ _ => allInh_repC A _ I.S _ I.hm _) hdec Pr
  generalize hσ : ((simTable (tableOutL H E Lf) pL (·.accepted = true) opn dg dec one fin capOf N _
    (fun _ _ => allInh_repC A _ I.S _ I.hm _) hdec).strategy Pr : Strategy (I.gameL H E Lf)) = σ at hle ⊢
  have hfin : prob (fun o : OutCL 𝔽 D Sl => o.accepted = true) (I.gameL H E Lf) σ ≠ ⊤ :=
    ne_top_of_le_ne_top ENNReal.one_ne_top (prob_le_one _ _ _)
  refine (ENNReal.toReal_mono hfin hle).trans ?_
  refine le_of_eq_of_le (Verity.Game.prob_toReal _ _ σ) ?_
  exact soundL hA H E Lf I σ hno

end FlockChain
