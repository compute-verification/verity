import Proofs.Flock.Masked.JointExtraction
import Proofs.Core.Game.Unambiguous
import Proofs.Flock.Chain.Knowledge
import security.Definitions.Argument

/-!
# Knowledge soundness of one compiled masked Flock table, as `Verity.Security.KnowledgeSound`

`Verity.Security.KnowledgeSound` at the compiled masked table (`maskedTable`, the one-table compiled session `sessionZC A Hs
[T]` by `maskedSession_single`) and the
table's own relation: a level-0 oracle the table's statement is committed to (`TabZK.Committed`). The reduction from a
committed masked table to the circuit relation (`CircuitStatement`, as `Chain/Relation.lean` does for the plain table) is
a separate step.

* **Coins, runs, verdict.** `Coins` of the game (`Chain/Coins.lean`), the honest verifier is its coins, a run is `play`,
  the verdict is the table's `accepted`.
* **The extractor**: `K` reruns on its seed's coins (`rerunAll`, exactly `K` reruns), then `maskedAnswer`, the level-0
  oracle filled from their verifying openings under the witness cap the first transcript carries (`extractTableZ`).
* `knowledge_sound_of_joint`: the step from a joint bound over a game's reruns to `KnowledgeSound`, for any game that
  starts with a message. The plain table's `knowledge_sound` proves the same step inline.
* **The error**, for a prover `σ` and `K ≥ 1`: `ε_c⁻(σ) + K·adv₀(σ) + N₀/(e·K)` (`maskedTable_knowledge_sound_joint`),
  with `ε_c⁻ = epsSZ` and `adv₀ = adv₀SZ`, functions of `σ`.
* **Assumptions**: `A.Correct`; none on the hash, whose collisions enter through `adv₀` and `ε_c⁻`'s fork terms.
-/

set_option autoImplicit false

namespace FlockChain

open Verity Verity.Game

open Classical in
/-- **Knowledge soundness from the joint bound of a game's reruns.** For a game that starts with a message `m` and
continues as `k m`: if, over `K` independent runs of `k m` and a fresh one, the fresh run has `Acc` while the runs fail
`Good m` with probability at most `B σ` (`hjoint`), and `answer` turns every `Good` list of runs into a witness in `R`
(`hans`), the extractor that reruns on its seed's `K` coins and answers `answer` is knowledge sound within `B σ`. -/
theorem knowledge_sound_of_joint {M β W : Type} (k : M → Game β) (Acc : β → Prop) (R : W → Prop)
    (Good : M → List β → Prop) (answer : List β → Option W) (runs : ℕ) (B : Strategy (Game.send M k) → ℝ)
    (hans : ∀ (σ : Strategy (Game.send M k)) (ts : Fin runs → Tape (k σ.1) σ.2),
      Good σ.1 (List.ofFn fun i => Tape.out (k σ.1) σ.2 (ts i)) →
        ∃ w, answer (List.ofFn fun i => Tape.out (k σ.1) σ.2 (ts i)) = some w ∧ R w)
    (hjoint : ∀ σ : Strategy (Game.send M k),
      expectN (k σ.1) σ.2 runs (fun bs => expect (ind fun o => Acc o ∧ ¬ Good σ.1 bs) (k σ.1) σ.2) ≤ B σ) :
    Security.KnowledgeSound (Statement := Unit) (Prover := Strategy (Game.send M k))
      (Seed := Fin runs → Coins (Game.send M k))
      (fun _ w => R w) id
      (fun σ c _ => play (Game.send M k) σ c)
      (fun _ o => Acc o)
      (fun Ex => ∀ x seed oracle, (Ex x seed).reruns oracle = runs)
      (fun σ _ ev => mean (fun r : Tape (Game.send M k) σ × (Fin runs → Tape (Game.send M k) σ) =>
          ind ev (embed _ σ r.1, fun i => embed _ σ (r.2 i))) ≤ B σ) := by
  refine ⟨fun _ seed => rerunAll runs seed answer, fun x seed oracle => reruns_rerunAll _ _ _ _, fun σ x => ?_⟩
  have hpt : ∀ r : Tape (Game.send M k) σ × (Fin runs → Tape (Game.send M k) σ),
      ind (fun r : Coins (Game.send M k) × (Fin runs → Coins (Game.send M k)) =>
          Acc (play (Game.send M k) σ (id r.1)) ∧
            ¬∃ w', (rerunAll runs r.2 answer).extract (fun c => play (Game.send M k) σ (id c)) = some w' ∧ R w')
        (embed (Game.send M k) σ r.1, fun i => embed (Game.send M k) σ (r.2 i)) ≤
      ind (fun o : β => Acc o ∧ ¬ Good σ.1 (List.ofFn fun i => Tape.out (Game.send M k) σ (r.2 i)))
        (Tape.out (Game.send M k) σ r.1) := by
    intro r
    refine ind_le_ind fun ⟨hacc, hnot⟩ => ?_
    simp only [id, play_embed] at hacc hnot
    refine ⟨hacc, fun hgood => hnot ?_⟩
    rw [extract_rerunAll]
    simp only [play_embed]
    exact hans σ r.2 hgood
  refine (mean_le hpt).trans ?_
  have e1 := expectN_eq_mean (k σ.1) σ.2 runs fun bs => expect (ind fun o => Acc o ∧ ¬ Good σ.1 bs) (k σ.1) σ.2
  refine le_of_eq_of_le (Eq.trans ?_ e1.symm) (hjoint σ)
  rw [mean_prod_right]
  refine mean_congr fun ts => ?_
  rw [expect_eq_mean]
  rfl

end FlockChain

namespace FlockChain.Masked

open FlockSoundness FlockSoundness.Model FlockSoundness.Accounting FlockSoundness.Discharge.ZkLink
  FlockSoundness.Discharge.ZkSession Verity Verity.Game FlockChain

variable {F K : Type} [Field F] [Fintype F] [DecidableEq F] [Field K] [Fintype K] [DecidableEq K] {mPts : ℕ}
variable {D Sl : Type} [Inhabited D] [Inhabited Sl]

theorem Game.All.map {α β : Type} {p : β → Prop} (f : α → β) : ∀ {g : Game α}, Game.All (fun a => p (f a)) g →
    Game.All p (g.map f)
  | .ret _, h => h
  | .send _ k, h => fun m => Game.All.map f (g := k m) (h m)
  | @Game.coin _ _ _ _ k, h => fun c => Game.All.map f (g := k c) (h c)

omit [Fintype K] in
/-- Every output of the table after its witness cap carries that cap. -/
theorem maskedTable_cap (A : Arith F K) (Hs : Hashes F D Sl) (T : TabZK F mPts) (cap₀ : Cap D) :
    Game.All (fun outs : List (OutZC F D Sl) => (outs.getD 0 dfltOutZC).cap₀ = cap₀)
      (sessAtZ [] [] (tabAfterZC A Hs T cap₀)) := by
  intro pts
  simp only [List.map_nil, List.nil_append, batch, Unambiguity.interleave_ret_right]
  refine Game.All.map _ (Game.All.map _ ?_)
  refine Game.All.bind (fun pend => ?_) _
  intro os
  rfl

/-- The extractor's answer from its transcripts: the level-0 oracle their openings fill, under the witness cap the
first transcript carries. -/
noncomputable def maskedAnswer (Hs : Hashes F D Sl) (T : TabZK F mPts) : List (List (OutZC F D Sl)) → Option (Oracle F)
  | [] => none
  | b :: bs => some (extractTableZ Hs T 0 (b.getD 0 dfltOutZC).cap₀ (b :: bs))

open Classical in
/-- **Knowledge soundness of one compiled masked Flock table.** For every prover `σ` of `maskedTable`, over uniform fresh
coins and a uniform seed of `K ≥ 1` coin vectors, the event that the honest verifier accepts and the extractor returns
no oracle the table is committed to has probability at most `ε_c⁻(σ) + K·adv₀(σ) + N₀/(e·K)`. The extractor makes
exactly `K` reruns and answers `maskedAnswer`. -/
theorem knowledge_sound (A : Arith F K) (hA : A.Correct) (Hs : Hashes F D Sl) (T : TabZK F mPts) (runs : ℕ)
    (hK : 1 ≤ runs) :
    Security.KnowledgeSound (Statement := Unit) (Prover := Strategy (maskedTable A Hs T))
      (Seed := Fin runs → Coins (maskedTable A Hs T))
      (fun _ C => T.Committed A C) id
      (fun σ c _ => play (maskedTable A Hs T) σ c)
      (fun _ outs => (outs.getD 0 dfltOutZC).accepted = true)
      (fun Ex => ∀ x seed oracle, (Ex x seed).reruns oracle = runs)
      (fun σ _ ev => mean (fun r : Tape (maskedTable A Hs T) σ × (Fin runs → Tape (maskedTable A Hs T) σ) =>
          ind ev (embed _ σ r.1, fun i => embed _ σ (r.2 i))) ≤
        epsSZ A Hs T [] [] (σ.1 0) σ.2 +
          (runs * adv₀SZ A Hs T [] [] (σ.1 0) σ.2 + 2 ^ (lvOf T.sch 0).logLen / (Real.exp 1 * runs))) := by
  refine knowledge_sound_of_joint (fun caps : Fin 1 → Cap D => sessAtZ [] [] (tabAfterZC A Hs T (caps 0)))
    (fun outs => (outs.getD 0 dfltOutZC).accepted = true) (fun C => T.Committed A C)
    (fun caps bs => T.Committed A (extractTableZ Hs T 0 (caps 0) bs)) (maskedAnswer Hs T) runs _ (fun σ ts hgood => ?_)
    (fun σ => maskedTable_knowledge_sound_joint A hA Hs T (σ.1 0) σ.2 runs hK)
  obtain ⟨runs', rfl⟩ : ∃ runs', runs = runs' + 1 := ⟨runs - 1, by omega⟩
  rw [List.ofFn_succ] at hgood ⊢
  have hcap : ((Tape.out (sessAtZ [] [] (tabAfterZC A Hs T (σ.1 0))) σ.2 (ts 0)).getD 0 dfltOutZC).cap₀ = σ.1 0 := by
    rw [← play_embed]
    exact Game.All.play (maskedTable_cap A Hs T (σ.1 0)) σ.2 _
  refine ⟨_, rfl, ?_⟩
  rw [hcap]
  exact hgood

end FlockChain.Masked
