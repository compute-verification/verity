import Proofs.Veil.TableKnowledgeSound

/-!
# Knowledge soundness of one compiled masked Flock table, for the circuit relation

`Masked.knowledge_sound` extracts a level-0 oracle the masked table is committed to (`TabZK.Committed`). This module
carries it to the relation the plain table's theorem is stated for, `Verity.Security.CircuitStatement.Holds`
(`Chain/Relation.lean`).

* `holds_of_committedZ`: a committed masked table holds a padded witness (`padWits`: the witness lanes of a family
  within the padded radius of the oracle) that satisfies the table's statement and gives a witness of the circuit
  statement, on a layout of the masked statement `T.S` with the port conditions of the plain reduction.
* `DecodesPadded`: the decoder specification for the padded level-0 code, every padded witness of an oracle listed.
* `decodeWitness`: the extractor's last step, the first listed padded witness that satisfies the statement, as a
  circuit witness.
* `knowledge_sound_circuit`, `knowledge_sound_embedded`: `Verity.Security.KnowledgeSound` of the compiled masked table
  for the circuit relation and for a caller's statement embedded in it, with the masked table's extractor followed by
  `decodeWitness`, exactly `K` reruns and the error of `Masked.knowledge_sound`.

`Verity.Security.KnowledgeSound.map` is the step from one relation to the other for any argument: an extractor's answer
read through a map that carries related witnesses to related witnesses.
-/

set_option autoImplicit false

namespace Verity.Security

namespace Extractor

variable {C T W W' : Type}

/-- The extractor with its answer read through `g`: the same reruns. -/
def mapOutput (g : Option W → Option W') : Extractor C T W → Extractor C T W'
  | output w => output (g w)
  | rerun c next => rerun c fun t => (next t).mapOutput g

theorem extract_mapOutput (oracle : C → T) (g : Option W → Option W') :
    ∀ E : Extractor C T W, (E.mapOutput g).extract oracle = g (E.extract oracle)
  | output _ => rfl
  | rerun c next => extract_mapOutput oracle g (next (oracle c))

theorem reruns_mapOutput (oracle : C → T) (g : Option W → Option W') :
    ∀ E : Extractor C T W, (E.mapOutput g).reruns oracle = E.reruns oracle
  | output _ => rfl
  | rerun c next => congrArg (· + 1) (reruns_mapOutput oracle g (next (oracle c)))

end Extractor

variable {Statement Witness Witness' Prover Verifier Coins Seed Transcript : Type}

/-- **Knowledge soundness through a map of witnesses.** If `g` carries every witness of `relation` to one of
`relation'`, the extractor followed by `g` is knowledge sound for `relation'` within the same bound, for any bound that
a smaller event keeps. -/
theorem KnowledgeSound.map {relation : Statement → Witness → Prop} {relation' : Statement → Witness' → Prop}
    {verifier : Coins → Verifier} {run : Prover → Verifier → Statement → Transcript}
    {accepts : Statement → Transcript → Prop}
    {efficient : (Statement → Seed → Extractor Coins Transcript Witness) → Prop}
    {efficient' : (Statement → Seed → Extractor Coins Transcript Witness') → Prop}
    {within : Prover → Statement → (Coins × Seed → Prop) → Prop} (g : Statement → Witness → Option Witness')
    (hg : ∀ x w, relation x w → ∃ w', g x w = some w' ∧ relation' x w')
    (heff : ∀ E, efficient E → efficient' fun x s => (E x s).mapOutput (·.bind (g x)))
    (hmono : ∀ P x (ev ev' : Coins × Seed → Prop), (∀ r, ev' r → ev r) → within P x ev → within P x ev')
    (h : KnowledgeSound relation verifier run accepts efficient within) :
    KnowledgeSound relation' verifier run accepts efficient' within := by
  obtain ⟨E, hE, hs⟩ := h
  refine ⟨_, heff E hE, fun P x => hmono P x _ _ (fun r hr => ⟨hr.1, ?_⟩) (hs P x)⟩
  rintro ⟨w, hw, hR⟩
  obtain ⟨w', hw', hR'⟩ := hg x w hR
  have hw : Extractor.extract (fun c => run P (verifier c) x) (E x r.2) = some w := hw
  refine hr.2 ⟨w', ?_, hR'⟩
  show Extractor.extract _ ((E x r.2).mapOutput _) = some w'
  rw [Extractor.extract_mapOutput, hw]
  exact hw'

end Verity.Security

namespace FlockChain.Masked

open FlockSoundness FlockSoundness.Model FlockSoundness.Accounting FlockSoundness.Discharge.ZkLink
  FlockSoundness.Discharge.ZkSession Verity Verity.Game FlockChain Spot.Sampling

variable {F K : Type} [Field F] [Fintype F] [DecidableEq F] [Field K] [Fintype K] [DecidableEq K] {mPts : ℕ}
variable {D Sl : Type}
variable {C : Boolean.Circuit} {n : ℕ} {P : Partition C n} {Blind : Type} {width : ℕ}

/-! ## The reduction -/

omit [Fintype K] [DecidableEq K] in
/-- **The reduction from the masked knowledge theorem's event**: a committed masked table holds a padded witness that
satisfies its statement and gives a witness of the circuit statement. -/
theorem holds_of_committedZ (A : Arith F K) (T : TabZK F mPts) (C₀ : Oracle F) (L : Layout T.S P)
    (Q : PortGates C Blind width) (commit : Security.Commitment Blind width) (hC : CommitComputed Q commit)
    (hpub : Published L Q) (hout : ∀ i k, Q.digest i k ∈ C.outputs) (h : T.Committed A C₀) :
    ∃ M ∈ padWits A T.sch T.t T.c₀ C₀, T.S.Satisfies (wit A T.S T.sch M) ∧
      (statement Q commit).Holds BoolOp.eval (witness L Q commit (wit A T.S T.sch M)) := by
  obtain ⟨M, hM, hsat⟩ := h
  exact ⟨M, hM, hsat, holds_of_satisfies L Q commit hC hpub hout hsat⟩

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
    (dec : Oracle F → List (Message F T.sch.k0 T.sch.level₀.logCols)) (L : Layout T.S P)
    (Q : PortGates C Blind width) (commit : Security.Commitment Blind width) (C₀ : Oracle F) :
    Option (statement Q commit).Witness :=
  ((dec C₀).find? fun M => decide (T.S.Satisfies (wit A T.S T.sch M))).map
    fun M => witness L Q commit (wit A T.S T.sch M)

omit [Fintype K] [DecidableEq K] in
/-- **A committed masked table decodes to a circuit witness.** -/
theorem decodeWitness_holds (A : Arith F K) (T : TabZK F mPts)
    (dec : Oracle F → List (Message F T.sch.k0 T.sch.level₀.logCols)) (hdec : DecodesPadded A T dec)
    (L : Layout T.S P) (Q : PortGates C Blind width) (commit : Security.Commitment Blind width)
    (hC : CommitComputed Q commit) (hpub : Published L Q) (hout : ∀ i k, Q.digest i k ∈ C.outputs) (C₀ : Oracle F)
    (h : T.Committed A C₀) :
    ∃ w, decodeWitness A T dec L Q commit C₀ = some w ∧ (statement Q commit).Holds BoolOp.eval w := by
  classical
  obtain ⟨M, hM, hsat, -⟩ := holds_of_committedZ A T C₀ L Q commit hC hpub hout h
  have hsome : ((dec C₀).find? fun M => decide (T.S.Satisfies (wit A T.S T.sch M))).isSome := by
    rw [List.find?_isSome]
    exact ⟨M, hdec C₀ M hM, decide_eq_true hsat⟩
  obtain ⟨M', hM'⟩ := Option.isSome_iff_exists.1 hsome
  have hsat' : T.S.Satisfies (wit A T.S T.sch M') :=
    of_decide_eq_true (List.find?_some (p := fun M => decide (T.S.Satisfies (wit A T.S T.sch M))) hM')
  refine ⟨witness L Q commit (wit A T.S T.sch M'), ?_, holds_of_satisfies L Q commit hC hpub hout hsat'⟩
  show Option.map _ (List.find? _ _) = _
  rw [hM']
  rfl

/-! ## The theorem -/

variable [Inhabited D] [Inhabited Sl]

open Classical in
/-- **Knowledge soundness of one compiled masked Flock table for the circuit relation.** For every prover `σ` of
`tableZC`, over uniform fresh coins and a uniform seed of `K ≥ 1` coin vectors, the event that the honest verifier
accepts and the extractor returns no witness in `R` has probability at most `ε_c⁻(σ) + K·adv₀(σ) + N₀/(e·K)`, for any
relation `R` that a map `f` carries every witness of the lowered circuit statement into. The extractor is the masked
table's (`extractorZ`, exactly `K` reruns) followed by `decodeWitness` and `f`. -/
theorem knowledge_sound_circuit (A : Arith F K) (hA : A.Correct) (Hs : Hashes F D Sl) (T : TabZK F mPts)
    (L : Layout T.S P) (Q : PortGates C Blind width) (commit : Security.Commitment Blind width)
    (hC : CommitComputed Q commit) (hpub : Published L Q) (hout : ∀ i k, Q.digest i k ∈ C.outputs)
    (dec : Oracle F → List (Message F T.sch.k0 T.sch.level₀.logCols)) (hdec : DecodesPadded A T dec) {W : Type}
    (R : W → Prop) (f : (statement Q commit).Witness → W)
    (hf : ∀ w, (statement Q commit).Holds BoolOp.eval w → R (f w)) (Kr : ℕ) (hK : 1 ≤ Kr) :
    Security.KnowledgeSound (Statement := Unit) (Prover := Strategy (tableZC A Hs T))
      (Seed := Fin Kr → Coins (tableZC A Hs T))
      (fun _ w => R w) id
      (fun σ c _ => play (tableZC A Hs T) σ c)
      (fun _ outs => (outs.getD 0 dfltOutZC).accepted = true)
      (fun Ex => ∀ x seed oracle, (Ex x seed).reruns oracle = Kr)
      (fun σ _ ev => mean (fun r : Tape (tableZC A Hs T) σ × (Fin Kr → Tape (tableZC A Hs T) σ) =>
          ind ev (embed _ σ r.1, fun i => embed _ σ (r.2 i))) ≤
        epsSZ A Hs T [] [] (σ.1 0) σ.2 +
          (Kr * adv₀SZ A Hs T [] [] (σ.1 0) σ.2 + 2 ^ (lvOf T.sch 0).logLen / (Real.exp 1 * Kr))) := by
  refine Security.KnowledgeSound.map (fun _ C₀ => (decodeWitness A T dec L Q commit C₀).map f) (fun _ C₀ h => ?_)
    (fun Ex hEx x seed oracle => ?_) (fun σ _ ev ev' h hev => ?_) (knowledge_sound A hA Hs T Kr hK)
  · obtain ⟨w, hw, hH⟩ := decodeWitness_holds A T dec hdec L Q commit hC hpub hout C₀ h
    exact ⟨f w, by rw [hw]; rfl, hf w hH⟩
  · rw [Security.Extractor.reruns_mapOutput]
    exact hEx x seed oracle
  · exact (mean_le fun r => ind_le_ind (h _)).trans hev

open Classical in
/-- **Knowledge soundness of the masked table for a statement read inside the lowered one**: a caller's statement `s`
about its own circuit under the same commitment, embedded in the lowered statement, at the same bound. -/
theorem knowledge_sound_embedded (A : Arith F K) (hA : A.Correct) (Hs : Hashes F D Sl) (T : TabZK F mPts)
    (L : Layout T.S P) (Q : PortGates C Blind width) (commit : Security.Commitment Blind width)
    (hC : CommitComputed Q commit) (hpub : Published L Q) (hout : ∀ i k, Q.digest i k ∈ C.outputs)
    (dec : Oracle F → List (Message F T.sch.k0 T.sch.level₀.logCols)) (hdec : DecodesPadded A T dec)
    {Op : ℕ → Type} {Dc : CircuitDescription Op} (eval : ∀ {n}, Op n → Bits n → Bool)
    (s : Security.CircuitStatement Dc commit) (e : Security.Embedding s (statement Q commit) eval BoolOp.eval)
    (Kr : ℕ) (hK : 1 ≤ Kr) :
    Security.KnowledgeSound (Statement := Unit) (Prover := Strategy (tableZC A Hs T))
      (Seed := Fin Kr → Coins (tableZC A Hs T))
      (fun _ w => s.Holds eval w) id
      (fun σ c _ => play (tableZC A Hs T) σ c)
      (fun _ outs => (outs.getD 0 dfltOutZC).accepted = true)
      (fun Ex => ∀ x seed oracle, (Ex x seed).reruns oracle = Kr)
      (fun σ _ ev => mean (fun r : Tape (tableZC A Hs T) σ × (Fin Kr → Tape (tableZC A Hs T) σ) =>
          ind ev (embed _ σ r.1, fun i => embed _ σ (r.2 i))) ≤
        epsSZ A Hs T [] [] (σ.1 0) σ.2 +
          (Kr * adv₀SZ A Hs T [] [] (σ.1 0) σ.2 + 2 ^ (lvOf T.sch 0).logLen / (Real.exp 1 * Kr))) :=
  knowledge_sound_circuit A hA Hs T L Q commit hC hpub hout dec hdec (fun w => s.Holds eval w) e.witness
    (fun _ h => e.holds h) Kr hK

end FlockChain.Masked
