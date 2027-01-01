module

public import Proofs.Flock.Masked.JointExtraction
public import Proofs.Core.Game.Unambiguous
public import Proofs.Constructions.Flock.Table.Knowledge
public import security.Definitions.Argument

/-!
# Knowledge soundness of one compiled masked Flock table

`maskedTable A Hs T` is the one-table compiled session (`maskedSession_single`). Its statement `T.S` is fixed; a caller's
relation `R` is reached through a map `f` of the witnesses of `T.S`, as for the plain table (`FlockArgument.knowledge_sound`).

* **The extractor's answer** (`answer`): from the reruns' outputs, the level-0 oracle their verifying openings fill
  under the witness cap the first carries (`filledOracle`), then the first padded witness of that oracle that satisfies
  `T.S` (the plain table's `decodeWitness` over `listPadded`), read through `f`.
* `rerun_sound`: `RerunSound` of the masked table for `answer`, with `B σ = ε_c⁻(σ) + runs·adv₀(σ) + N₀/(e·runs)`
  (`epsSZ`, `adv₀SZ`, `N₀ = 2^{logLen₀}`), for `runs ≥ 1`. `knowledge_sound` is its `Security.KnowledgeSound`.
* **Assumptions**: `A.Correct`; none on the hash, whose collisions enter through `adv₀` and `ε_c⁻`'s fork terms.
-/

@[expose] public section

set_option autoImplicit false

namespace FlockArgument.Masked

open FlockSoundness FlockSoundness.Model FlockSoundness.Accounting FlockSoundness.Discharge.ZkLink
  FlockSoundness.Discharge.ZkSession Verity Verity.Game FlockArgument

variable {F K : Type} [Field F] [Fintype F] [DecidableEq F] [Field K] [Fintype K] [DecidableEq K] {mPts : ℕ}
variable {D Sl : Type} [Inhabited D] [Inhabited Sl]

omit [Fintype K] in
/-- Every output of the table after its witness cap carries that cap. -/
theorem maskedTable_cap (A : Arith F K) (Hs : Hashes F D Sl) (T : TabZK F mPts) (cap₀ : Cap D)
    (outs : List (OutZC F D Sl)) (h : Reaches (sessAtZ [] [] (tabAfterZC A Hs T cap₀)) outs) :
    (outs.getD 0 dfltOutZC).cap₀ = cap₀ := by
  obtain ⟨pts, h⟩ := h
  simp only [List.map_nil, List.nil_append, batch, Unambiguity.interleave_ret_right] at h
  obtain ⟨pair, hpair, rfl⟩ := Unambiguity.reaches_map.1 h
  obtain ⟨out, hout, rfl⟩ := Unambiguity.reaches_map.1 hpair
  obtain ⟨pend, -, os, rfl⟩ := reaches_bind hout
  rfl

/-- The level-0 oracle the reruns' verifying openings fill, under the witness cap the first transcript carries. -/
noncomputable def filledOracle (Hs : Hashes F D Sl) (T : TabZK F mPts) : List (List (OutZC F D Sl)) → Option (Oracle F)
  | [] => none
  | b :: bs => some (extractTableZ Hs T 0 (b.getD 0 dfltOutZC).cap₀ (b :: bs))

/-! ## From the filled oracle to a witness -/

open Classical in
/-- Every padded witness of an oracle, the witness lanes of every family within the padded radius of it, as a list. -/
noncomputable def listPadded (A : Arith F K) (T : TabZK F mPts) (C₀ : Oracle F) :
    List (Message F T.sch.k0 T.sch.level₀.logCols) :=
  (Finset.univ.filter fun M => M ∈ padWits A T.sch T.t T.c₀ C₀).toList

/-- **The extractor's answer**: the oracle the reruns fill, decoded to a witness of the table's statement, read through
`f`. -/
noncomputable def answer (A : Arith F K) (Hs : Hashes F D Sl) (T : TabZK F mPts) {W : Type} (f : Witness T.S.m → W)
    (bs : List (List (OutZC F D Sl))) : Option W :=
  (filledOracle Hs T bs).bind fun C₀ => (decodeWitness A T.S T.sch (listPadded A T C₀)).map f

/-- **The masked table's knowledge error** for the prover `σ` and `runs` reruns: `ε_c⁻(σ) + runs·adv₀(σ) + N₀/(e·runs)`.
-/
noncomputable def knowledgeError (A : Arith F K) (Hs : Hashes F D Sl) (T : TabZK F mPts) (runs : ℕ)
    (σ : Strategy (maskedTable A Hs T)) : ℝ :=
  epsSZ A Hs T [] [] (σ.1 0) σ.2 +
    (runs * adv₀SZ A Hs T [] [] (σ.1 0) σ.2 + 2 ^ (lvOf T.sch 0).logLen / (Real.exp 1 * runs))

/-- **The masked table's extractor is knowledge sound.** For any relation `R` that `f` carries every witness of the
table's statement into, and `runs ≥ 1`: over a fresh run and `runs` reruns of any prover `σ`, the verifier accepts
while `answer` is no witness in `R` with probability at most `knowledgeError`. -/
theorem rerun_sound (A : Arith F K) (hA : A.Correct) (Hs : Hashes F D Sl) (T : TabZK F mPts) {W : Type}
    (R : W → Prop) (f : Witness T.S.m → W) (hf : ∀ z, T.S.Satisfies z → R (f z)) (runs : ℕ) (hK : 1 ≤ runs) :
    RerunSound (maskedTable A Hs T) (fun outs => (outs.getD 0 dfltOutZC).accepted = true) R (answer A Hs T f) runs
      (knowledgeError A Hs T runs) := by
  have h : RerunSound (maskedTable A Hs T) (fun outs => (outs.getD 0 dfltOutZC).accepted = true)
      (fun C₀ => T.Committed A C₀) (filledOracle Hs T) runs (knowledgeError A Hs T runs) := by
    refine RerunSound.of_expectN
      (fun σ bs outs => (outs.getD 0 dfltOutZC).accepted = true ∧
        ¬ T.Committed A (extractTableZ Hs T 0 (σ.1 0) bs)) (fun σ seed outs hacc hmiss => ?_) fun σ =>
        (expectN_send (fun caps : Fin 1 → Cap D => sessAtZ [] [] (tabAfterZC A Hs T (caps 0))) σ runs _).trans_le <|
          maskedTable_knowledge_sound_joint A hA Hs T (σ.1 0) σ.2 runs hK
    have hgood := of_not_not fun h => hmiss ⟨hacc, h⟩
    obtain ⟨runs', rfl⟩ : ∃ runs', runs = runs' + 1 := ⟨runs - 1, by omega⟩
    rw [List.ofFn_succ] at hgood ⊢
    have hcap : ((play (maskedTable A Hs T) σ (seed 0)).getD 0 dfltOutZC).cap₀ = σ.1 0 :=
      maskedTable_cap A Hs T (σ.1 0) _ (reaches_play _ σ.2 (seed 0 σ.1))
    refine ⟨_, rfl, ?_⟩
    rw [hcap]
    exact hgood
  classical
  refine h.map (fun C₀ => (decodeWitness A T.S T.sch (listPadded A T C₀)).map f) fun C₀ hC => ?_
  obtain ⟨M, hM, hsatM⟩ := hC
  obtain ⟨z, hz, hsat⟩ := decodeWitness_satisfies A T.S T.sch (listPadded A T C₀)
    ⟨M, by simp [listPadded, hM], hsatM⟩
  exact ⟨f z, by rw [hz]; rfl, hf z hsat⟩

open Classical in
/-- **Knowledge soundness of one compiled masked Flock table**, as `Verity.Security.KnowledgeSound`, for the extractor
`Extractor.rerunAll (List.ofFn seed) (answer A Hs T f)`. -/
theorem knowledge_sound (A : Arith F K) (hA : A.Correct) (Hs : Hashes F D Sl) (T : TabZK F mPts) {W : Type}
    (R : W → Prop) (f : Witness T.S.m → W) (hf : ∀ z, T.S.Satisfies z → R (f z)) (runs : ℕ) (hK : 1 ≤ runs) :
    Security.KnowledgeSound (Statement := Unit) (Prover := Strategy (maskedTable A Hs T))
      (Seed := Fin runs → Coins (maskedTable A Hs T))
      (fun _ w => R w) id (fun σ c _ => play (maskedTable A Hs T) σ c)
      (fun _ outs => (outs.getD 0 dfltOutZC).accepted = true)
      (fun Ex => Ex = fun _ seed => Security.Extractor.rerunAll (List.ofFn seed) (answer A Hs T f))
      (fun σ _ ev => prRuns (maskedTable A Hs T) σ runs ev ≤ knowledgeError A Hs T runs σ) :=
  (rerun_sound A hA Hs T R f hf runs hK).knowledgeSound _ rfl

end FlockArgument.Masked
