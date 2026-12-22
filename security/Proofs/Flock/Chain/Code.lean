import Proofs.Flock.Chain.Sound
import Proofs.Flock.Chain.Executable
import Proofs.Flock.Soundness.Refine.LiveCompiled

/-!
# From the table game to the verifier that runs

The theorems of this chain are about one table's compiled game `tableC`, whose Merkle leaves are the
unsalted `H(encode row)`. The verifier that runs is `Flock.verify spec tabs record proofs`, on a session a
prover writes against live coins.

* **The code's run** is the deployed live session `Refine.liveTable`: the prover sends the root, the
  challenger draws the two link points, each round the prover submits a rep's bytes and the challenger draws
  that round's coins, and the prover sends the two proof files. Its verdict `pL` is any event of the outcome,
  for the executable `Flock.verify … = .ok ()` on the session directory written from it.
* **`live_sound`**: against any live prover, the code accepts a table statement no witness satisfies with
  probability at most `ε_sound` of the simulated game prover (`Refine.simTable`), given `Refine.Decodes`.
  No event is added: the simulation loses nothing. `live_sound_table` is the same for the executable's
  statement `t.statement l` (`Executable.lean`).
* **`Decodes`** is the remaining hypothesis and is deterministic: on every outcome the code accepts, each
  rep's game runs on the tape decoded from its stream and its proof file, and the game's verdict on those
  runs holds. `Refine.verify_refines_ofCircuit` gives its runs and verdict from `Flock.verify … = .ok ()` on
  the record; that the challenger's retained round bytes decode to the messages the proof files replay is
  not proved.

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

Which game. A statement under `hm96-sha512/v1` leaves (`Tags.circuit`, the tags of the experimental
runtime's fixture) is checked against salted leaves, which is `tableCL` at `Refine.leaf512`, not `tableC`.
The deployed tree has the salted soundness theorem (`table_sound_compiledL`) and the salted simulation
(`Discharge.Exec.live_le_sessionBL`); it has no salted knowledge theorem. The theorems here are the
unsalted form, `flock-leaf/sha512-unsalted`.
-/

set_option autoImplicit false

namespace FlockChain

open FlockSoundness FlockSoundness.Model FlockSoundness.Accounting FlockSoundness.Refine Verity Verity.Game
open Verity.Flock.Argument

local notation "𝔽" => FlockLevel3.GF128

variable {K : Type} [Field K] [Fintype K] [DecidableEq K] {D : Type} [Inhabited D]

open Classical in
/-- **Soundness at the code.** Against any live prover `Pr`, the code's verdict `pL` holds on a table
statement no witness satisfies with probability at most `ε_sound` of the simulated prover. -/
theorem live_sound (A : Arith 𝔽 K) (hA : A.Correct) (H : List UInt8 → D) (E : Merkle.Enc (List 𝔽) D)
    (S : Statement) (m k0 : ℕ) (l₀ l₁ : Level) (rest : List Level) (ext : ℕ)
    (hsch : fast100 S.m = some ⟨m, k0, l₀ :: l₁ :: rest, ext⟩) (hm : 13 ≤ S.m) (ptLocal mPts : ℕ)
    (hlay : S.LinkLayout ptLocal mPts) (pL : LiveOut mPts → Prop) (opn : Array ByteArray → Opens 𝔽 D)
    (dg : ByteArray → ByteArray) (dec : ℕ → ByteArray → List FlockSoundness.Game.Msg) (one : ℕ → Bool)
    (fin : Fin 2 → Array ByteArray → List FlockSoundness.Game.Msg) (capOf : ByteArray → Cap D) (N : ℕ)
    (hdec : Decodes (tableOut H E) pL (·.accepted = true) opn dec one fin capOf
      (fun pts (r : Fin 2) => repC (D := D) A r.val S ⟨m, k0, l₀ :: l₁ :: rest, ext⟩ hm (extraClaims S ptLocal mPts pts)))
    (Pr : Strategy (liveTable dg mPts N)) (hno : ∀ z : Witness S.m, ¬ S.Satisfies z) :
    (prob pL (liveTable dg mPts N) Pr).toReal ≤
      soundError A H E S m k0 l₀ l₁ rest ext (fast100_shape S.m _ hsch).2.1 hm ptLocal mPts
        ((simTable (tableOut H E) pL (·.accepted = true) opn dg dec one fin capOf N _
          (fun _ _ => allInh_repC A _ S _ hm _) hdec).strategy Pr) := by
  have hle := live_le_tableC A H E S ⟨m, k0, l₀ :: l₁ :: rest, ext⟩ hm ptLocal mPts pL opn dg dec one fin capOf N hdec Pr
  generalize hσ : ((simTable (tableOut H E) pL (·.accepted = true) opn dg dec one fin capOf N _
    (fun _ _ => allInh_repC A _ S _ hm _) hdec).strategy Pr :
      Strategy (tableC A H E S ⟨m, k0, l₀ :: l₁ :: rest, ext⟩ hm ptLocal mPts)) = σ at hle ⊢
  have hfin : prob (fun o : OutC 𝔽 D => o.accepted = true)
      (tableC A H E S ⟨m, k0, l₀ :: l₁ :: rest, ext⟩ hm ptLocal mPts) σ ≠ ⊤ :=
    ne_top_of_le_ne_top ENNReal.one_ne_top (prob_le_one _ _ _)
  refine (ENNReal.toReal_mono hfin hle).trans ?_
  refine le_of_eq_of_le (Verity.Game.prob_toReal _ _ σ) ?_
  refine (expect_mono (fun out => ind_le_ind (q := fun out : OutC 𝔽 D => out.accepted = true ∧
    ¬ Committed A S ⟨m, k0, l₀ :: l₁ :: rest, ext⟩
      (C0star A H E S ⟨m, k0, l₀ :: l₁ :: rest, ext⟩ hm ptLocal mPts σ.1 σ.2))
    fun h => ⟨h, fun hc => hc.elim fun M hM => hno _ hM.2⟩) _ σ).trans ?_
  exact table_sound_compiled A hA H E S m k0 l₀ l₁ rest ext hsch hm ptLocal mPts hlay σ

open Classical in
/-- **Soundness at the code for the executable's statement**: the code accepts while `t.statement l` has no
witness with probability at most `ε_sound` of the simulated prover. -/
theorem live_sound_table (A : Arith 𝔽 K) (hA : A.Correct) (H : List UInt8 → D) (E : Merkle.Enc (List 𝔽) D)
    (S : Statement) (m k0 : ℕ) (l₀ l₁ : Level) (rest : List Level) (ext : ℕ)
    (hsch : fast100 S.m = some ⟨m, k0, l₀ :: l₁ :: rest, ext⟩) (hm : 13 ≤ S.m) (ptLocal mPts : ℕ)
    (hlay : S.LinkLayout ptLocal mPts) (pL : LiveOut mPts → Prop) (opn : Array ByteArray → Opens 𝔽 D)
    (dg : ByteArray → ByteArray) (dec : ℕ → ByteArray → List FlockSoundness.Game.Msg) (one : ℕ → Bool)
    (fin : Fin 2 → Array ByteArray → List FlockSoundness.Game.Msg) (capOf : ByteArray → Cap D) (N : ℕ)
    (hdec : Decodes (tableOut H E) pL (·.accepted = true) opn dec one fin capOf
      (fun pts (r : Fin 2) => repC (D := D) A r.val S ⟨m, k0, l₀ :: l₁ :: rest, ext⟩ hm (extraClaims S ptLocal mPts pts)))
    (Pr : Strategy (liveTable dg mPts N)) {t : Table} (p : Placed t S) (l : Security.Ports t.circuit.Gate 1024)
    (salt : Fin l.length → Fin 1536 → Fin (2 ^ S.m)) (hopen : RowsOpen p l salt)
    (hno : ¬∃ w, (t.statement l).Holds Op.eval w) :
    (prob pL (liveTable dg mPts N) Pr).toReal ≤
      soundError A H E S m k0 l₀ l₁ rest ext (fast100_shape S.m _ hsch).2.1 hm ptLocal mPts
        ((simTable (tableOut H E) pL (·.accepted = true) opn dg dec one fin capOf N _
          (fun _ _ => allInh_repC A _ S _ hm _) hdec).strategy Pr) :=
  live_sound A hA H E S m k0 l₀ l₁ rest ext hsch hm ptLocal mPts hlay pL opn dg dec one fin capOf N hdec Pr
    fun _ hz => hno ⟨_, p.holds l salt hopen hz⟩

end FlockChain
