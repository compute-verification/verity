import Proofs.Flock.Argument.Table.Sound
import Proofs.Flock.Argument.Statement.Executable
import Proofs.Flock.Soundness.Refine.LiveCompiled
import Proofs.Flock.Soundness.Discharge.Exec.CompiledTableL

/-!
# From the table game to the verifier that runs

The theorems of this chain are about one table's compiled game under a leaf scheme (`PlainTable.game`, the
deployed `tableCL`). The verifier that runs is `Flock.verify spec tabs record proofs`, on a session a
prover writes against live coins.

* **The code's run** is the deployed live session `Refine.liveTable`: the prover sends the root, the
  challenger draws the two link points, each round the prover submits a rep's bytes and the challenger draws
  that round's coins, and the prover sends the two proof files. Its verdict `pL` is any event of the outcome,
  for the executable `Flock.verify … = .ok ()` on the session directory written from it.
* **`live_sound`**: against any live prover, the code accepts a table statement no witness satisfies with
  probability at most `ε_sound` of the simulated game prover (`Refine.simTable`), given `Refine.Decodes`.
  No event is added: the simulation loses nothing. `live_sound_table` is the same for the executable's
  statement `t.statement l` (`Statement/Executable.lean`).
* **`Decodes`** is the hypothesis here and is deterministic: on every outcome the code accepts, each
  rep's game runs on the tape decoded from its stream and its proof file, and the game's verdict on those
  runs holds, with the openings and salts the proof files decode to. At Core's run it is a theorem for hm96
  leaves (`decodes`, `Run/Sound.lean`): `Refine.verify_refines_hm96` gives the runs and verdict from
  `Flock.verify … = .ok ()` on the record, and `tapesDecode` (`Run/Decode.lean`) that the retained round bytes
  decode to the messages the proof files replay, for a session spec that retains rounds.

The coins. The game's coins are the code's: the live session draws the link points and each round's field
elements uniformly, after the bytes they answer, and the simulation passes each to the game unchanged.
* Each rep's first six coins are drawn and read by neither the code nor the game (`zerocheck` discards
  them). Soundness does not use them.
* The link points are `2·mPts` field elements, of which a statement's regions read the first coordinates
  and the block coordinates. The game draws all of them uniformly, so unread coordinates cost nothing.
* The coin tree's openings are not checked by `Flock.verify`. These theorems need none: they take the
  coins as the live session's uniform draws. That a challenger's coins are those draws is the model's
  premise and not a theorem.
* The unit sample reaches the proof only through the statement: the public values of its regions. The
  theorems hold at each fixed statement, so they ask nothing more of the sample.

Which game. A statement under `hm96-sha512/v1` leaves (`Tags.circuit`) is checked against salted leaves: the game
at `Refine.leaf512`, with the proof files' salts in the openings' message. A statement under
`flock-leaf/sha512-unsalted` is the game at `Refine.leafPlain`. `live_sound` is one statement for both.
-/

set_option autoImplicit false

namespace FlockArgument

open FlockSoundness FlockSoundness.Model FlockSoundness.Accounting FlockSoundness.Refine
open FlockSoundness.Discharge.Exec Verity Verity.Game
open Verity.Flock.Argument

local notation "𝔽" => FlockLevel3.GF128

variable {K : Type} [Field K] [Fintype K] [DecidableEq K] {D Sl : Type} [Inhabited D] [Inhabited Sl]

open Classical in
/-- **The table's output under a leaf scheme**: both repetitions' verdicts, and both openings against the cap.
The deployed tree names the same map `Discharge.Exec.tableOutL`, in a module above its sampled headline; the
chain states it here, so that Flock's proof does not import a sampling design. -/
noncomputable def tableOut (H : List UInt8 → D) (E : Merkle.Enc (List 𝔽) D) (Lf : Merkle.Leaf (List 𝔽) Sl D H)
    (cap : Cap D) (pend : PendL 𝔽 D × PendL 𝔽 D) (os : Opens 𝔽 D × Salts Sl) : OutCL 𝔽 D Sl :=
  ⟨pend.1.verdict os.1 && pend.2.verdict os.1 &&
    decide (OpensOKL H E Lf cap 0 pend.1 os.1 os.2 ∧ OpensOKL H E Lf cap 1 pend.2 os.1 os.2), cap, pend, os.1, os.2⟩

open Classical in
/-- **Soundness at the code.** Against any live prover `Pr`, the code's verdict `pL` holds on a table
statement no witness satisfies with probability at most `ε_sound` of the simulated prover, under any leaf scheme. -/
theorem live_sound {A : Arith 𝔽 K} (hA : A.Correct) (H : List UInt8 → D) (E : Merkle.Enc (List 𝔽) D)
    (Lf : Merkle.Leaf (List 𝔽) Sl D H) (I : PlainTable A) (pL : LiveOut I.mPts → Prop)
    (opn : Array ByteArray → Opens 𝔽 D × Salts Sl) (dg : ByteArray → ByteArray)
    (dec : ℕ → ByteArray → List FlockSoundness.Game.Msg) (one : ℕ → Bool)
    (fin : Fin 2 → Array ByteArray → List FlockSoundness.Game.Msg) (capOf : ByteArray → Cap D) (N : ℕ)
    (hdec : Decodes (tableOut H E Lf) pL (·.accepted = true) opn dec one fin capOf
      (fun pts (r : Fin 2) => repC (D := D) A r.val I.S I.sch I.hm (extraClaims I.S I.ptLocal I.mPts pts)))
    (Pr : Strategy (liveTable dg I.mPts N)) (hno : ∀ z : Witness I.S.m, ¬ I.S.Satisfies z) :
    (prob pL (liveTable dg I.mPts N) Pr).toReal ≤
      I.soundError H E Lf ((simTable (tableOut H E Lf) pL (·.accepted = true) opn dg dec one fin capOf N _
        (fun _ _ => allInh_repC A _ I.S _ I.hm _) hdec).strategy Pr) := by
  have hle := live_le (tableOut H E Lf) pL (·.accepted = true) opn dg dec one fin capOf N _
    (fun _ _ => allInh_repC A _ I.S _ I.hm _) hdec Pr
  generalize hσ : ((simTable (tableOut H E Lf) pL (·.accepted = true) opn dg dec one fin capOf N _
    (fun _ _ => allInh_repC A _ I.S _ I.hm _) hdec).strategy Pr : Strategy (I.game H E Lf)) = σ at hle ⊢
  have hfin : prob (fun o : OutCL 𝔽 D Sl => o.accepted = true) (I.game H E Lf) σ ≠ ⊤ :=
    ne_top_of_le_ne_top ENNReal.one_ne_top (prob_le_one _ _ _)
  refine (ENNReal.toReal_mono hfin hle).trans ?_
  refine le_of_eq_of_le (Verity.Game.prob_toReal _ _ σ) ?_
  exact (sound hA H E Lf I σ).expect_le hno

open Classical in
/-- **Soundness at the code for the executable's statement**: the code accepts while `t.statement l` has no
witness with probability at most `ε_sound` of the simulated prover. -/
theorem live_sound_table {A : Arith 𝔽 K} (hA : A.Correct) (H : List UInt8 → D) (E : Merkle.Enc (List 𝔽) D)
    (Lf : Merkle.Leaf (List 𝔽) Sl D H) (I : PlainTable A) (pL : LiveOut I.mPts → Prop)
    (opn : Array ByteArray → Opens 𝔽 D × Salts Sl) (dg : ByteArray → ByteArray)
    (dec : ℕ → ByteArray → List FlockSoundness.Game.Msg) (one : ℕ → Bool)
    (fin : Fin 2 → Array ByteArray → List FlockSoundness.Game.Msg) (capOf : ByteArray → Cap D) (N : ℕ)
    (hdec : Decodes (tableOut H E Lf) pL (·.accepted = true) opn dec one fin capOf
      (fun pts (r : Fin 2) => repC (D := D) A r.val I.S I.sch I.hm (extraClaims I.S I.ptLocal I.mPts pts)))
    (Pr : Strategy (liveTable dg I.mPts N)) {t : Table} (p : Placed t I.S)
    (l : Security.Ports t.circuit.Gate 1024) (salt : Fin l.length → Fin 1536 → Fin (2 ^ I.S.m))
    (hopen : RowsOpen p l salt) (hno : ¬∃ w, (t.statement l).Holds Op.eval w) :
    (prob pL (liveTable dg I.mPts N) Pr).toReal ≤
      I.soundError H E Lf ((simTable (tableOut H E Lf) pL (·.accepted = true) opn dg dec one fin capOf N _
        (fun _ _ => allInh_repC A _ I.S _ I.hm _) hdec).strategy Pr) :=
  live_sound hA H E Lf I pL opn dg dec one fin capOf N hdec Pr fun _ hz => hno ⟨_, p.holds l salt hopen hz⟩

end FlockArgument
