module

public import Proofs.Constructions.Flock.Run.Knowledge
public import Proofs.Flock.Masked.KnowledgeSound

/-!
# Knowledge soundness of a code from its simulation as the masked table game

`knowledge_sound_masked_code`: the masked table's knowledge error carried to a code whose runs are plays of its game.
-/

@[expose] public section

namespace FlockArgument.Masked

open FlockSoundness FlockSoundness.Model FlockSoundness.Accounting FlockSoundness.Discharge.ZkLink
  FlockSoundness.Discharge.ZkSession Verity Verity.Game FlockArgument

universe u

variable {F K : Type} [Field F] [Fintype F] [DecidableEq F] [Field K] [Fintype K] [DecidableEq K] {mPts : ℕ}
variable {D Sl : Type} [Inhabited D] [Inhabited Sl]

/-- What the extractor reads of a masked play: its level-0 openings that verify under the strategy's cap. -/
noncomputable def openings (Hs : Hashes F D Sl) (T : TabZK F mPts) {A : Arith F K}
    (σ : Strategy (maskedTable A Hs T)) (outs : List (OutZC F D Sl)) :
    Fin (2 ^ (lvOf T.sch 0).logLen) → Option (Fin (width₀ T) → F) :=
  op₀Z Hs.H Hs.E Hs.Lf T (σ.1 0) (outs.getD 0 dfltOutZC)

open Classical in
/-- A code whose runs are the plays of a masked table's game accepts, while the extractor of `runs` reruns returns no
witness in `R`, with probability at most the masked knowledge error at the simulated strategy. -/
theorem knowledge_sound_masked_code (A : Arith F K) (hA : A.Correct) (Hs : Hashes F D Sl) (T : TabZK F mPts)
    {W : Type} (R : W → Prop) (f : Witness T.S.m → W) (hf : ∀ z, T.S.Satisfies z → R (f z))
    {Ω Tr : Type} {Prover : Type u} [Fintype Ω] [Nonempty Ω] (run : Prover → Ω → Tr) (accepts : Tr → Prop)
    (sim : Simulates run accepts (maskedTable A Hs T) (fun outs => (outs.getD 0 dfltOutZC).accepted = true)
      (openings Hs T)) (runs : ℕ) (hK : 1 ≤ runs) :
    RerunKnowledgeAt run accepts R runs fun P => knowledgeError A Hs T runs (sim.strategy P) :=
  knowledge_sound_opened R (fun _ _ => 0) (fun v => T.Committed A (tabOfW (width₀ T) (lvOf T.sch 0).logLen v))
    (fun v => (decodeWitness A T.S T.sch (listPadded A T (tabOfW (width₀ T) (lvOf T.sch 0).logLen v))).map f)
    (fun v ⟨M, hM, hsat⟩ => by
      obtain ⟨z, hz, hsat⟩ := decodeWitness_satisfies A T.S T.sch (listPadded A T
        (tabOfW (width₀ T) (lvOf T.sch 0).logLen v)) ⟨M, by simp [listPadded, hM], hsat⟩
      exact ⟨f z, by rw [hz]; rfl, hf z hsat⟩)
    (fun σ => knowledgeError A Hs T runs σ) runs
    (fun σ => (expectN_send (fun caps : Fin 1 → Cap D => sessAtZ [] [] (tabAfterZC A Hs T (caps 0))) σ runs _).trans_le
      (maskedTable_knowledge_sound_joint A hA Hs T (σ.1 0) σ.2 runs hK)) run accepts sim

end FlockArgument.Masked
