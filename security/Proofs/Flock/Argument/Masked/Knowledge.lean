import Proofs.Flock.Argument.Run.Knowledge
import Proofs.Flock.Masked.KnowledgeSound

/-!
# Knowledge soundness of the code, from a simulation into the masked table game

`knowledge_sound_masked_code`: the masked instance of `knowledge_sound_sim` (`Run/Knowledge.lean`), as
`knowledge_sound_code` is the plain one. From a `Simulates` into `maskedTable` with `read` the verifying level-0
openings under the strategy's cap (`op₀Z … (σ.1 0)`), `Security.KnowledgeSound` of the code with the masked table's
`knowledgeError` at the simulated strategy. The extractor fills the padded level-0 oracle with the first opening a
rerun's transcript shows at each position and decodes it (`decodeWitness` over `listPadded`), as `Masked.answer` does.
-/

set_option autoImplicit false

namespace FlockArgument.Masked

open FlockSoundness FlockSoundness.Model FlockSoundness.Accounting FlockSoundness.Discharge.ZkLink
  FlockSoundness.Discharge.ZkSession Verity Verity.Game FlockArgument

universe u

variable {F K : Type} [Field F] [Fintype F] [DecidableEq F] [Field K] [Fintype K] [DecidableEq K] {mPts : ℕ}
variable {D Sl : Type} [Inhabited D] [Inhabited Sl]

/-- **What the extractor reads of a masked play**: its level-0 openings that verify under the strategy's cap. -/
noncomputable def openings (Hs : Hashes F D Sl) (T : TabZK F mPts) {A : Arith F K}
    (σ : Strategy (maskedTable A Hs T)) (outs : List (OutZC F D Sl)) :
    Fin (2 ^ (lvOf T.sch 0).logLen) → Option (Fin (width₀ T) → F) :=
  op₀Z Hs.H Hs.E Hs.Lf T (σ.1 0) (outs.getD 0 dfltOutZC)

open Classical in
/-- **Knowledge soundness of the code, from a simulation into the masked table.** If the code's runs are the plays
of a masked table's compiled game as far as their verifying level-0 openings (`Simulates … openings`), then over
uniform coins and a uniform seed of `runs ≥ 1` coin vectors, the code accepts while the extractor returns no witness
in `R` with probability at most `knowledgeError A Hs T runs σ` at the simulated strategy `σ`. -/
theorem knowledge_sound_masked_code (A : Arith F K) (hA : A.Correct) (Hs : Hashes F D Sl) (T : TabZK F mPts)
    {W : Type} (R : W → Prop) (f : Witness T.S.m → W) (hf : ∀ z, T.S.Satisfies z → R (f z))
    {Ω Tr : Type} {Prover : Type u} [Fintype Ω] [Nonempty Ω] (run : Prover → Ω → Tr) (accepts : Tr → Prop)
    (sim : Simulates run accepts (maskedTable A Hs T) (fun outs => (outs.getD 0 dfltOutZC).accepted = true)
      (openings Hs T)) (runs : ℕ) (hK : 1 ≤ runs) :
    Security.KnowledgeSound (Statement := Unit) (Prover := Prover) (Seed := Fin runs → Ω)
      (fun _ w => R w) id (fun P ω _ => run P ω) (fun _ t => accepts t)
      (fun Ex => ∀ x seed oracle, (Ex x seed).reruns oracle = runs)
      (fun P _ ev => Claims.Pr ev ≤ knowledgeError A Hs T runs (sim.strategy P)) := by
  let table : List (Fin (2 ^ (lvOf T.sch 0).logLen) → Option (Fin (width₀ T) → F)) → Oracle F :=
    fun vs => tabOfW (width₀ T) (lvOf T.sch 0).logLen (Extract.firstTable (fun v => v) (fun _ _ => 0) vs)
  refine knowledge_sound_sim R (fun vs => (decodeWitness A T.S T.sch (listPadded A T (table vs))).map f)
    (fun (σ : Strategy (maskedTable A Hs T)) (bs : List (List (OutZC F D Sl))) (outs : List (OutZC F D Sl)) =>
      (outs.getD 0 dfltOutZC).accepted = true ∧ ¬ T.Committed A (extractTableZ Hs T 0 (σ.1 0) bs))
    (fun σ => knowledgeError A Hs T runs σ) runs (fun σ bs outs hacc hm => ?_)
    (fun σ => (expectN_send (fun caps : Fin 1 → Cap D => sessAtZ [] [] (tabAfterZC A Hs T (caps 0))) σ runs _).trans_le
      (maskedTable_knowledge_sound_joint A hA Hs T (σ.1 0) σ.2 runs hK))
    run accepts sim
  have htab : table (bs.map (openings Hs T σ)) = extractTableZ Hs T 0 (σ.1 0) bs := by
    show tabOfW _ _ (Extract.firstTable _ _ (List.map _ _)) = _
    rw [firstTable_map]
    rfl
  obtain ⟨M, hM, hsatM⟩ := of_not_not fun h => hm ⟨hacc, h⟩
  obtain ⟨z, hz, hsat⟩ := decodeWitness_satisfies A T.S T.sch (listPadded A T (extractTableZ Hs T 0 (σ.1 0) bs))
    ⟨M, by simp [listPadded, hM], hsatM⟩
  exact ⟨f z, by rw [htab, hz]; rfl, hf z hsat⟩

end FlockArgument.Masked
