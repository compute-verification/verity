import Proofs.Flock.Soundness.Knowledge
import Proofs.Flock.Chain.Table
import Proofs.Flock.Chain.Relation
import Proofs.Core.Game.Rerun

/-!
# Knowledge soundness of one plain Flock table

`Game.KnowledgeSoundAt` at one table's game (`PlainTable.game`), the statement fixed with the table.
`knowledge_sound_uniform` (`Uniform.lean`) quantifies over statements.

* **Coins, runs, verdict.** The honest verifier is the game's coins (`Game.Coins`), a run is `Game.play`, the
  verdict is the output's `accepted`, and the probability is over a fresh play and the seed's (`Game.prRuns`).
* **The extractor.** It reruns the prover on the `reruns` coins of its seed (`Extractor.rerunAll`), reads the
  level-0 cap from the first transcript, fills the level-0 table with the first verifying opening at each
  position (`extractTable`), and returns the packed witness of a message within the level-0 radius of that
  table whose witness satisfies the statement, when there is one (`answer`). `rerun_sound` is its bound
  (`Game.RerunSound`).
* **The error**, for a prover `σ` and `reruns ≥ 1`, is `ε_know(σ, reruns)` (`PlainTable.knowledgeError`,
  from `table_knowledge_sound_joint_tight`).
* **The assumptions** are the deployed theorem's: `A.Correct`, and the table's schedule and link layout
  (`PlainTable`).
* `knowledge_sound` is for the witnesses satisfying the table's statement. `knowledge_sound_circuit` reads them
  as witnesses of a lowered circuit statement (`Lowered`), and `knowledge_sound_table` (`Executable.lean`) as
  witnesses of the executable's.
-/

set_option autoImplicit false

namespace FlockChain

open FlockSoundness FlockSoundness.Model FlockSoundness.Accounting Verity Verity.Game Spot.Sampling

variable {F K : Type} [Field F] [Fintype F] [DecidableEq F] [Field K] [Fintype K] [DecidableEq K]
variable {D : Type} [Inhabited D]

/-- **The list-decoding spec**: the decoder lists every message whose encoding is within the level-0
radius of the table. -/
def DecodesWithin (A : Arith F K) (sch : Schedule)
    (dec : Oracle F → List (Message F sch.k0 sch.level₀.logCols)) : Prop :=
  ∀ T M, M ∈ closeMsgs A sch T → M ∈ dec T

open Classical in
/-- A decoder that meets the spec: every message, filtered by distance. -/
noncomputable def listAll (A : Arith F K) (sch : Schedule) (T : Oracle F) :
    List (Message F sch.k0 sch.level₀.logCols) :=
  (Finset.univ.filter fun M => M ∈ closeMsgs A sch T).toList

omit [DecidableEq F] [Fintype K] [DecidableEq K] [Inhabited D] in
theorem listAll_decodes (A : Arith F K) (sch : Schedule) : DecodesWithin A sch (listAll A sch) := by
  classical
  intro T M h
  simp [listAll, h]

open Classical in
/-- **The extractor's answer** from its transcripts: the level-0 table their openings fill, under the cap
the first transcript carries, and the packed witness of a message within the level-0 radius of it that
satisfies the statement. -/
noncomputable def answer {A : Arith F K} (H : List UInt8 → D) (E : Merkle.Enc (List F) D) (I : PlainTable A) :
    List (OutC F D) → Option (Witness I.S.m)
  | [] => none
  | first :: more =>
    if h : Committed A I.S I.sch (extractTable H E I.sch first.cap₀ (first :: more)) then
      some (wit A I.S I.sch h.choose)
    else none

omit [Fintype K] [Inhabited D] in
/-- Every output of the table after the level-0 cap carries that cap. -/
theorem tableCmp_cap (A : Arith F K) (H : List UInt8 → D) (E : Merkle.Enc (List F) D) (S : Statement)
    (sch : Schedule) (hm : 13 ≤ S.m) (ptLocal mPts : ℕ) (cap : Cap D) (out : OutC F D)
    (h : Reaches (tableCmp A H E S sch hm ptLocal mPts cap) out) : out.cap₀ = cap := by
  obtain ⟨pts, h⟩ := h
  obtain ⟨pend, -, opens, rfl⟩ := reaches_bind h
  rfl

open Classical in
/-- **The plain table's extractor is knowledge sound.** For every prover `σ` of the table's game, over a fresh
play and `reruns ≥ 1` more, the verifier accepts while `answer` of the reruns is no witness satisfying the
table's statement with probability at most `ε_know(σ, reruns)`. -/
theorem rerun_sound {A : Arith F K} (hA : A.Correct) (H : List UInt8 → D) (E : Merkle.Enc (List F) D)
    (I : PlainTable A) (reruns : ℕ) (hreruns : 1 ≤ reruns) :
    RerunSound (I.game H E) (fun out => out.accepted = true) I.S.Satisfies (answer H E I) reruns
      fun σ => I.knowledgeError H E σ reruns := by
  refine RerunSound.of_expectN
    (fun σ outs out => out.accepted = true ∧ ¬ Committed A I.S I.sch (extractTable H E I.sch σ.1 outs))
    (fun σ seed out haccepted hmiss => ?_) fun σ =>
      (expectN_send (tableCmp A H E I.S I.sch I.hm I.ptLocal I.mPts) σ reruns _).trans_le <|
        table_knowledge_sound_joint_tight A hA H E I.S I.m I.k0 I.l₀ I.l₁ I.rest I.ext I.hsch I.hm I.ptLocal
          I.mPts I.hlay σ reruns hreruns
  have hcommitted := of_not_not fun h => hmiss ⟨haccepted, h⟩
  obtain ⟨reruns, rfl⟩ : ∃ k, reruns = k + 1 := ⟨reruns - 1, by omega⟩
  rw [List.ofFn_succ] at hcommitted ⊢
  rw [← tableCmp_cap A H E I.S I.sch I.hm I.ptLocal I.mPts σ.1 _ (reaches_play _ σ.2 (seed 0 σ.1))]
    at hcommitted
  exact ⟨_, dite_eq_left hcommitted, hcommitted.choose_spec.2⟩

/-- **Knowledge soundness of one plain Flock table**, for the witnesses satisfying the table's statement, with
an extractor of exactly `reruns ≥ 1` reruns and the error `ε_know(σ, reruns)`. -/
theorem knowledge_sound {A : Arith F K} (hA : A.Correct) (H : List UInt8 → D) (E : Merkle.Enc (List F) D)
    (I : PlainTable A) (reruns : ℕ) (hreruns : 1 ≤ reruns) :
    KnowledgeSoundAt (I.game H E) (fun out => out.accepted = true) I.S.Satisfies reruns
      fun σ => I.knowledgeError H E σ reruns :=
  (rerun_sound hA H E I reruns hreruns).knowledgeSoundAt

variable {C : Boolean.Circuit} {n : ℕ} {P : Partition C n} {Blind : Type} {width : ℕ}
variable {commit : Security.Commitment Blind width}

open Classical in
/-- **Knowledge soundness of one plain Flock table for the circuit relation**: the extractor's witness read
as a witness of the lowered circuit statement (`Lowered.witness`), at the same error. -/
theorem knowledge_sound_circuit {A : Arith F K} (hA : A.Correct) (H : List UInt8 → D)
    (E : Merkle.Enc (List F) D) (I : PlainTable A) (lowered : Lowered I.S P commit) (reruns : ℕ)
    (hreruns : 1 ≤ reruns) :
    KnowledgeSoundAt (I.game H E) (fun out => out.accepted = true) (lowered.statement.Holds BoolOp.eval)
      reruns fun σ => I.knowledgeError H E σ reruns :=
  (knowledge_sound hA H E I reruns hreruns).map lowered.witness fun _ => lowered.holds

end FlockChain
