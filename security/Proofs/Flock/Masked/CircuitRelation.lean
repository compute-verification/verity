import Proofs.Flock.Masked.KnowledgeSound
import Proofs.Flock.Chain.Relation
import security.Proofs.Protocols.Embedding

/-!
# Knowledge soundness of one compiled masked Flock table, for the circuit relation

`Masked.knowledge_sound` extracts a level-0 oracle the masked table is committed to (`TabZK.Committed`). This module
carries it to the relation the plain table's theorem is stated for, `Verity.Security.CircuitStatement.Holds`
(`Chain/Relation.lean`).

* `holds_of_committed`: a committed masked table holds a padded witness (`padWits`: the witness lanes of a family
  within the padded radius of the oracle) that satisfies the table's statement and gives a witness of the circuit
  statement, on a layout of the masked statement `T.S` with the port conditions of the plain reduction.
* `DecodesPadded`: the decoder specification for the padded level-0 code, every padded witness of an oracle listed.
* `decodeWitness`: the extractor's last step, the first listed padded witness that satisfies the statement, as a
  circuit witness.
* `knowledge_sound_circuit`, `knowledge_sound_embedded`: `Verity.Security.KnowledgeSound` of the compiled masked table
  for the circuit relation and for a caller's statement embedded in it, with the masked table's extractor followed by
  `decodeWitness`, exactly `K` reruns and the error of `Masked.knowledge_sound`.

The step from one relation to the other is `Game.KnowledgeSoundAt.filterMap`.
-/

set_option autoImplicit false

namespace FlockChain.Masked

open FlockSoundness FlockSoundness.Model FlockSoundness.Accounting FlockSoundness.Discharge.ZkLink
  FlockSoundness.Discharge.ZkSession Verity Verity.Game FlockChain Spot.Sampling

variable {F K : Type} [Field F] [Fintype F] [DecidableEq F] [Field K] [Fintype K] [DecidableEq K] {mPts : ℕ}
variable {D Sl : Type}
variable {C : Boolean.Circuit} {n : ℕ} {P : Partition C n} {Blind : Type} {width : ℕ}
variable {commit : Security.Commitment Blind width}

/-! ## The reduction -/

omit [Fintype K] [DecidableEq K] in
/-- **The reduction from the masked knowledge theorem's event**: a committed masked table holds a padded witness that
satisfies its statement and gives a witness of the circuit statement. -/
theorem holds_of_committed (A : Arith F K) (T : TabZK F mPts) (C₀ : Oracle F) (lowered : Lowered T.S P commit)
    (h : T.Committed A C₀) :
    ∃ M ∈ padWits A T.sch T.t T.c₀ C₀, T.S.Satisfies (wit A T.S T.sch M) ∧
      lowered.statement.Holds BoolOp.eval (lowered.witness (wit A T.S T.sch M)) := by
  obtain ⟨M, hM, hsat⟩ := h
  exact ⟨M, hM, hsat, lowered.holds hsat⟩

/-! ## The decoder -/

/-- **The decoder specification for the padded level-0 code**: the decoder lists every padded witness of an oracle,
the witness lanes of every family within the padded radius of it. -/
def DecodesPadded (A : Arith F K) (T : TabZK F mPts)
    (dec : Oracle F → List (Message F T.sch.k0 T.sch.level₀.logCols)) : Prop :=
  ∀ C₀ M, M ∈ padWits A T.sch T.t T.c₀ C₀ → M ∈ dec C₀

open Classical in
/-- A decoder that meets the specification: every message, filtered by membership. -/
noncomputable def listPadded (A : Arith F K) (T : TabZK F mPts) (C₀ : Oracle F) :
    List (Message F T.sch.k0 T.sch.level₀.logCols) :=
  (Finset.univ.filter fun M => M ∈ padWits A T.sch T.t T.c₀ C₀).toList

omit [Fintype K] [DecidableEq K] in
theorem listPadded_decodes (A : Arith F K) (T : TabZK F mPts) : DecodesPadded A T (listPadded A T) := by
  classical
  intro C₀ M h
  simp [listPadded, h]

open Classical in
/-- **The extractor's last step**: the first listed padded witness of the oracle whose packed witness satisfies the
table's statement, as a circuit witness. -/
noncomputable def decodeWitness (A : Arith F K) (T : TabZK F mPts)
    (dec : Oracle F → List (Message F T.sch.k0 T.sch.level₀.logCols)) (lowered : Lowered T.S P commit)
    (C₀ : Oracle F) :
    Option lowered.statement.Witness :=
  ((dec C₀).find? fun M => decide (T.S.Satisfies (wit A T.S T.sch M))).map
    fun M => lowered.witness (wit A T.S T.sch M)

omit [Fintype K] [DecidableEq K] in
/-- **A committed masked table decodes to a circuit witness.** -/
theorem decodeWitness_holds (A : Arith F K) (T : TabZK F mPts)
    (dec : Oracle F → List (Message F T.sch.k0 T.sch.level₀.logCols)) (hdec : DecodesPadded A T dec)
    (lowered : Lowered T.S P commit) (C₀ : Oracle F) (h : T.Committed A C₀) :
    ∃ w, decodeWitness A T dec lowered C₀ = some w ∧ lowered.statement.Holds BoolOp.eval w := by
  classical
  obtain ⟨M, hM, hsat, -⟩ := holds_of_committed A T C₀ lowered h
  have hsome : ((dec C₀).find? fun M => decide (T.S.Satisfies (wit A T.S T.sch M))).isSome := by
    rw [List.find?_isSome]
    exact ⟨M, hdec C₀ M hM, decide_eq_true hsat⟩
  obtain ⟨M', hM'⟩ := Option.isSome_iff_exists.1 hsome
  have hsat' : T.S.Satisfies (wit A T.S T.sch M') :=
    of_decide_eq_true (List.find?_some (p := fun M => decide (T.S.Satisfies (wit A T.S T.sch M))) hM')
  refine ⟨lowered.witness (wit A T.S T.sch M'), ?_, lowered.holds hsat'⟩
  show Option.map _ (List.find? _ _) = _
  rw [hM']
  rfl

/-! ## The theorem -/

variable [Inhabited D] [Inhabited Sl]

open Classical in
/-- **Knowledge soundness of one compiled masked Flock table for the circuit relation.** For every prover `σ` of
`maskedTable`, over uniform fresh coins and a uniform seed of `K ≥ 1` coin vectors, the event that the honest verifier
accepts and the extractor returns no witness in `R` has probability at most `knowledgeError runs σ`, for any
relation `R` that a map `f` carries every witness of the lowered circuit statement into. The extractor is the masked
table's (`maskedAnswer` on exactly `K` reruns) followed by `decodeWitness` and `f`. -/
theorem knowledge_sound_circuit (A : Arith F K) (hA : A.Correct) (Hs : Hashes F D Sl) (T : TabZK F mPts)
    (lowered : Lowered T.S P commit)
    (dec : Oracle F → List (Message F T.sch.k0 T.sch.level₀.logCols)) (hdec : DecodesPadded A T dec) {W : Type}
    (R : W → Prop) (f : lowered.statement.Witness → W)
    (hf : ∀ w, lowered.statement.Holds BoolOp.eval w → R (f w)) (runs : ℕ) (hK : 1 ≤ runs) :
    KnowledgeSoundAt (maskedTable A Hs T) (fun outs => (outs.getD 0 dfltOutZC).accepted = true)
      R runs (knowledgeError A Hs T runs) := by
  refine (knowledge_sound A hA Hs T runs hK).filterMap (fun C₀ => (decodeWitness A T dec lowered C₀).map f)
    fun C₀ h => ?_
  obtain ⟨w, hw, hH⟩ := decodeWitness_holds A T dec hdec lowered C₀ h
  exact ⟨f w, by rw [hw]; rfl, hf w hH⟩

open Classical in
/-- **Knowledge soundness of the masked table for a statement read inside the lowered one**: a caller's statement `s`
about its own circuit under the same commitment, embedded in the lowered statement, at the same bound. -/
theorem knowledge_sound_embedded (A : Arith F K) (hA : A.Correct) (Hs : Hashes F D Sl) (T : TabZK F mPts)
    (lowered : Lowered T.S P commit)
    (dec : Oracle F → List (Message F T.sch.k0 T.sch.level₀.logCols)) (hdec : DecodesPadded A T dec)
    {Op : ℕ → Type} {Dc : CircuitDescription Op} (eval : ∀ {n}, Op n → Bits n → Bool)
    (s : Security.CircuitStatement Dc commit) (e : Security.Embedding s lowered.statement eval BoolOp.eval)
    (runs : ℕ) (hK : 1 ≤ runs) :
    KnowledgeSoundAt (maskedTable A Hs T) (fun outs => (outs.getD 0 dfltOutZC).accepted = true)
      (fun w => s.Holds eval w) runs (knowledgeError A Hs T runs) :=
  knowledge_sound_circuit A hA Hs T lowered dec hdec (fun w => s.Holds eval w) e.witness
    (fun _ h => e.holds h) runs hK

end FlockChain.Masked
