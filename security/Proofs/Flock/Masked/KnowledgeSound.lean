import Proofs.Flock.Masked.JointExtraction
import Proofs.Core.Game.Unambiguous
import Proofs.Core.Game.Argument

/-!
# Knowledge soundness of one compiled masked Flock table, as `Verity.Security.KnowledgeSound`

`Verity.Security.KnowledgeSound` at the compiled masked table (`maskedTable`, the one-table compiled session `sessionZC A Hs
[T]` by `maskedSession_single`) and the
table's own relation: a level-0 oracle the table's statement is committed to (`TabZK.Committed`). The reduction from a
committed masked table to the circuit relation (`CircuitStatement`, as `Chain/Relation.lean` does for the plain table) is
a separate step.

* **Coins, runs, verdict.** `Game.Coins` of the game, the honest verifier is its coins, a run is `Game.play`, the
  verdict is the table's `accepted` (`Game.KnowledgeSoundAt`).
* **The extractor**: `K` reruns on its seed's coins (`Extractor.rerunAll`, exactly `K` reruns), then `maskedAnswer`,
  the level-0 oracle filled from their verifying openings under the witness cap the first transcript carries
  (`extractTableZ`). The step from the joint bound over the reruns is `Game.KnowledgeSoundAt.of_expectN`.
* **The error**, for a prover `σ` and `K ≥ 1`: `ε_c⁻(σ) + K·adv₀(σ) + N₀/(e·K)` (`maskedTable_knowledge_sound_joint`),
  with `ε_c⁻ = epsSZ` and `adv₀ = adv₀SZ`, functions of `σ`.
* **Assumptions**: `A.Correct`; none on the hash, whose collisions enter through `adv₀` and `ε_c⁻`'s fork terms.
-/

set_option autoImplicit false

namespace FlockChain.Masked

open FlockSoundness FlockSoundness.Model FlockSoundness.Accounting FlockSoundness.Discharge.ZkLink
  FlockSoundness.Discharge.ZkSession Verity Verity.Game FlockChain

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

/-- The extractor's answer from its transcripts: the level-0 oracle their openings fill, under the witness cap the
first transcript carries. -/
noncomputable def maskedAnswer (Hs : Hashes F D Sl) (T : TabZK F mPts) : List (List (OutZC F D Sl)) → Option (Oracle F)
  | [] => none
  | b :: bs => some (extractTableZ Hs T 0 (b.getD 0 dfltOutZC).cap₀ (b :: bs))

/-- **The masked table's knowledge error at a prover**, for an extractor of `runs` reruns:
`ε_c⁻(σ) + runs·adv₀(σ) + N₀/(e·runs)`. -/
noncomputable def knowledgeError (A : Arith F K) (Hs : Hashes F D Sl) (T : TabZK F mPts) (runs : ℕ)
    (σ : Strategy (maskedTable A Hs T)) : ℝ :=
  epsSZ A Hs T [] [] (σ.1 0) σ.2 +
    (runs * adv₀SZ A Hs T [] [] (σ.1 0) σ.2 + 2 ^ (lvOf T.sch 0).logLen / (Real.exp 1 * runs))

open Classical in
/-- **Knowledge soundness of one compiled masked Flock table.** For every prover `σ` of `maskedTable`, over a fresh
play and a seed of `runs ≥ 1` more, the event that the honest verifier accepts and the extractor returns no oracle the
table is committed to has probability at most `knowledgeError runs σ`. The extractor makes exactly `runs` reruns and
answers `maskedAnswer`. -/
theorem knowledge_sound (A : Arith F K) (hA : A.Correct) (Hs : Hashes F D Sl) (T : TabZK F mPts) (runs : ℕ)
    (hK : 1 ≤ runs) :
    KnowledgeSoundAt (maskedTable A Hs T) (fun outs => (outs.getD 0 dfltOutZC).accepted = true)
      (fun C => T.Committed A C) runs (knowledgeError A Hs T runs) := by
  refine KnowledgeSoundAt.of_expectN (maskedTable A Hs T) _ _ runs (maskedAnswer Hs T)
    (fun σ bs outs => (outs.getD 0 dfltOutZC).accepted = true ∧
      ¬ T.Committed A (extractTableZ Hs T 0 (σ.1 0) bs)) _ (fun σ seed outs hacc hmiss => ?_) fun σ =>
      (expectN_send (fun caps : Fin 1 → Cap D => sessAtZ [] [] (tabAfterZC A Hs T (caps 0))) σ runs _).trans_le <|
        maskedTable_knowledge_sound_joint A hA Hs T (σ.1 0) σ.2 runs hK
  have hgood := of_not_not fun h => hmiss ⟨hacc, h⟩
  obtain ⟨runs', rfl⟩ : ∃ runs', runs = runs' + 1 := ⟨runs - 1, by omega⟩
  rw [List.ofFn_succ] at hgood ⊢
  refine ⟨_, rfl, ?_⟩
  have hcap : ((play (maskedTable A Hs T) σ (seed 0)).getD 0 dfltOutZC).cap₀ = σ.1 0 :=
    maskedTable_cap A Hs T (σ.1 0) _ (reaches_play _ σ.2 (seed 0 σ.1))
  rw [hcap]
  exact hgood

end FlockChain.Masked
