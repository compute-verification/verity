import Proofs.Veil.TableKnowledge
import Proofs.Flock.Chain.Knowledge
import security.Definitions.Argument

/-!
# Knowledge soundness of one compiled masked Flock table, as `Verity.Security.KnowledgeSound`

`Verity.Security.KnowledgeSound` at the compiled masked table (`tableZC`, the one-table compiled session `sessionZC A Hs
[T]` by `sessionZC_single`) and the
table's own relation: a level-0 oracle the table's statement is committed to (`TabZK.Committed`). The reduction from a
committed masked table to the circuit relation (`CircuitStatement`, as `Chain/Relation.lean` does for the plain table) is
a separate step.

* **Coins, runs, verdict.** `Coins` of the game (`Chain/Coins.lean`), the honest verifier is its coins, a run is `play`,
  the verdict is the table's `accepted`.
* **The extractor** (`extractorZ`): `K` reruns on its seed's coins (`rerunAll`, exactly `K` reruns), then the level-0
  oracle filled from their verifying openings under the witness cap the first transcript carries (`extractTableZ`).
* **The error**, for a prover `σ` and `K ≥ 1`: `ε_c⁻(σ) + K·adv₀(σ) + N₀/(e·K)` (`tableZ_knowledge_sound_joint_tight`),
  with `ε_c⁻ = epsSZ` and `adv₀ = adv₀SZ`, functions of `σ`.
* **Assumptions**: `A.Correct`; none on the hash, whose collisions enter through `adv₀` and `ε_c⁻`'s fork terms.
-/

set_option autoImplicit false

namespace FlockChain.Masked

open FlockSoundness FlockSoundness.Model FlockSoundness.Accounting FlockSoundness.Discharge.ZkLink
  FlockSoundness.Discharge.ZkSession Verity Verity.Game FlockChain

variable {F K : Type} [Field F] [Fintype F] [DecidableEq F] [Field K] [Fintype K] [DecidableEq K] {mPts : ℕ}
variable {D Sl : Type} [Inhabited D] [Inhabited Sl]

theorem interleave_ret {α β : Type} (b : β) : ∀ g : Game α, g.interleave (.ret b) = g.map fun a => (a, b)
  | .ret _ => rfl
  | .send _ _ => rfl
  | @Game.coin _ _ _ _ _ => rfl

theorem Game.All.map {α β : Type} {p : β → Prop} (f : α → β) : ∀ {g : Game α}, Game.All (fun a => p (f a)) g →
    Game.All p (g.map f)
  | .ret _, h => h
  | .send _ k, h => fun m => Game.All.map f (g := k m) (h m)
  | @Game.coin _ _ _ _ k, h => fun c => Game.All.map f (g := k c) (h c)

omit [Fintype K] in
/-- Every output of the table after its witness cap carries that cap. -/
theorem sessAtZ_cap (A : Arith F K) (Hs : Hashes F D Sl) (T : TabZK F mPts) (cap₀ : Cap D) :
    Game.All (fun outs : List (OutZC F D Sl) => (outs.getD 0 dfltOutZC).cap₀ = cap₀)
      (sessAtZ [] [] (tabAfterZC A Hs T cap₀)) := by
  intro pts
  simp only [List.map_nil, List.nil_append, batch, interleave_ret]
  refine Game.All.map _ (Game.All.map _ ?_)
  refine Game.All.bind (fun pend => ?_) _
  intro os
  rfl

/-- The extractor's answer from its transcripts: the level-0 oracle their openings fill, under the witness cap the
first transcript carries. -/
noncomputable def answerZ (Hs : Hashes F D Sl) (T : TabZK F mPts) : List (List (OutZC F D Sl)) → Option (Oracle F)
  | [] => none
  | b :: bs => some (extractTableZ Hs T 0 (b.getD 0 dfltOutZC).cap₀ (b :: bs))

/-- **The extractor**: `K` reruns on the seed's coins, then `answerZ`. -/
noncomputable def extractorZ (Hs : Hashes F D Sl) (T : TabZK F mPts) {Co : Type} (Kr : ℕ) :
    Unit → (Fin Kr → Co) → Security.Extractor Co (List (OutZC F D Sl)) (Oracle F) :=
  fun _ seed => rerunAll Kr seed (answerZ Hs T)

open Classical in
/-- **Knowledge soundness of one compiled masked Flock table.** For every prover `σ` of `tableZC`, over uniform fresh
coins and a uniform seed of `K ≥ 1` coin vectors, the event that the honest verifier accepts and the extractor returns
no oracle the table is committed to has probability at most `ε_c⁻(σ) + K·adv₀(σ) + N₀/(e·K)`. The extractor makes
exactly `K` reruns. -/
theorem knowledge_sound (A : Arith F K) (hA : A.Correct) (Hs : Hashes F D Sl) (T : TabZK F mPts) (Kr : ℕ)
    (hK : 1 ≤ Kr) :
    Security.KnowledgeSound (Statement := Unit) (Prover := Strategy (tableZC A Hs T))
      (Seed := Fin Kr → Coins (tableZC A Hs T))
      (fun _ C => T.Committed A C) id
      (fun σ c _ => play (tableZC A Hs T) σ c)
      (fun _ outs => (outs.getD 0 dfltOutZC).accepted = true)
      (fun Ex => ∀ x seed oracle, (Ex x seed).reruns oracle = Kr)
      (fun σ _ ev => mean (fun r : Tape (tableZC A Hs T) σ × (Fin Kr → Tape (tableZC A Hs T) σ) =>
          ind ev (embed _ σ r.1, fun i => embed _ σ (r.2 i))) ≤
        epsSZ A Hs T [] [] (σ.1 0) σ.2 +
          (Kr * adv₀SZ A Hs T [] [] (σ.1 0) σ.2 + 2 ^ (lvOf T.sch 0).logLen / (Real.exp 1 * Kr))) := by
  refine ⟨extractorZ Hs T Kr, fun x seed oracle => reruns_rerunAll _ _ _ _, fun σ x => ?_⟩
  have hpt : ∀ r : Tape (tableZC A Hs T) σ × (Fin Kr → Tape (tableZC A Hs T) σ),
      ind (fun r : Coins (tableZC A Hs T) × (Fin Kr → Coins (tableZC A Hs T)) =>
          ((play (tableZC A Hs T) σ (id r.1)).getD 0 dfltOutZC).accepted = true ∧
            ¬∃ w', (extractorZ Hs T Kr x r.2).extract (fun c => play (tableZC A Hs T) σ (id c)) = some w' ∧ T.Committed A w')
        (embed (tableZC A Hs T) σ r.1, fun i => embed (tableZC A Hs T) σ (r.2 i)) ≤
      ind (fun outs : List (OutZC F D Sl) => (outs.getD 0 dfltOutZC).accepted = true ∧
          ¬ T.Committed A (extractTableZ Hs T 0 (σ.1 0) (List.ofFn fun i => Tape.out (tableZC A Hs T) σ (r.2 i))))
        (Tape.out (tableZC A Hs T) σ r.1) := by
    intro r
    refine ind_le_ind fun ⟨hacc, hnot⟩ => ?_
    simp only [id, play_embed] at hacc hnot
    refine ⟨hacc, fun hcom => hnot ?_⟩
    show ∃ w', (rerunAll Kr _ _).extract _ = some w' ∧ _
    rw [extract_rerunAll]
    simp only [play_embed]
    obtain ⟨Kr', rfl⟩ : ∃ Kr', Kr = Kr' + 1 := ⟨Kr - 1, by omega⟩
    rw [List.ofFn_succ] at hcom ⊢
    have hcap : ((Tape.out (tableZC A Hs T) σ (r.2 0)).getD 0 dfltOutZC).cap₀ = σ.1 0 := by
      rw [← play_embed]
      exact Game.All.play (sessAtZ_cap A Hs T (σ.1 0)) σ.2 _
    refine ⟨_, rfl, ?_⟩
    rw [hcap]
    exact hcom
  refine (mean_le hpt).trans ?_
  have hdep := tableZ_knowledge_sound_joint_tight A hA Hs T (σ.1 0) σ.2 Kr hK
  have e1 := FlockChain.expectN_eq_mean (sessAtZ [] [] (tabAfterZC A Hs T (σ.1 0))) σ.2 Kr fun bs =>
    expect (ind fun outs : List (OutZC F D Sl) => (outs.getD 0 dfltOutZC).accepted = true ∧
      ¬ T.Committed A (extractTableZ Hs T 0 (σ.1 0) bs)) (sessAtZ [] [] (tabAfterZC A Hs T (σ.1 0))) σ.2
  refine le_of_eq_of_le (Eq.trans ?_ e1.symm) hdep
  rw [FlockChain.mean_prod_right]
  refine FlockChain.mean_congr fun ts => ?_
  rw [FlockChain.expect_eq_mean]
  rfl

end FlockChain.Masked
