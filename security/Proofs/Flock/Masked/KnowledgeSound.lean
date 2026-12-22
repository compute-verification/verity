import Proofs.Flock.Masked.JointExtraction
import Proofs.Core.Game.Unambiguous
import Proofs.Flock.Chain.Knowledge
import security.Definitions.Argument

/-!
# Knowledge soundness of one compiled masked Flock table

## Any game

* `RerunSound g accepts R answer runs B`: **the conclusion of a knowledge theorem, for a named extractor**. For every
  prover `σ` of `g`, over a uniform fresh tape and `runs` uniform independent tapes, the fresh run is accepted while
  `answer` of the `runs` outputs is no witness in `R` with probability at most `B σ`. The extractor is not quantified:
  it reruns the prover `runs` times and returns `answer` of what it saw.
* `RerunSound.knowledgeSound`: it is `Verity.Security.KnowledgeSound` for the extractor `rerunAll runs seed answer`,
  with exactly `runs` reruns. `RerunSound.map`: a witness map carries it from one relation to another.
* `rerunSound_of_joint`: it follows, for a game that starts with a message, from the joint bound over the reruns of
  the game after that message.

## The masked table

`maskedTable A Hs T` is the one-table compiled session (`maskedSession_single`). Its statement `T.S` is fixed; a caller's
relation `R` is reached through a map `f` of the witnesses of `T.S`, as for the plain table (`FlockChain.knowledge_sound`).

* **The extractor's answer** (`answer`): from the reruns' outputs, the level-0 oracle their verifying openings fill
  under the witness cap the first carries (`filledOracle`), then the first padded witness of that oracle that satisfies
  `T.S` (`decodeWitness`, over `padWits`), read through `f`.
* `rerun_sound`: `RerunSound` of the masked table for `answer`, with `B σ = ε_c⁻(σ) + runs·adv₀(σ) + N₀/(e·runs)`
  (`epsSZ`, `adv₀SZ`, `N₀ = 2^{logLen₀}`), for `runs ≥ 1`. `knowledge_sound` is its `Security.KnowledgeSound`.
* **Assumptions**: `A.Correct`; none on the hash, whose collisions enter through `adv₀` and `ε_c⁻`'s fork terms.
-/

set_option autoImplicit false

namespace FlockChain

open Verity Verity.Game

variable {β W W' : Type}

open Classical in
/-- **A named extractor is knowledge sound**: rerun the prover `runs` times, answer `answer` of the outputs. Over a
uniform fresh tape and `runs` uniform independent tapes, the fresh run is accepted while the answer is no witness in
`R` with probability at most `B σ`. -/
def RerunSound (g : Game β) (accepts : β → Prop) (R : W → Prop) (answer : List β → Option W) (runs : ℕ)
    (B : Strategy g → ℝ) : Prop :=
  ∀ σ : Strategy g, mean (fun r : Tape g σ × (Fin runs → Tape g σ) =>
    ind (fun p : β × List β => accepts p.1 ∧ ¬ ∃ w, answer p.2 = some w ∧ R w)
      (Tape.out g σ r.1, List.ofFn fun i => Tape.out g σ (r.2 i))) ≤ B σ

/-- **A witness map carries `RerunSound` to another relation**: answer through `φ`. -/
theorem RerunSound.map {g : Game β} {accepts : β → Prop} {R : W → Prop} {answer : List β → Option W} {runs : ℕ}
    {B : Strategy g → ℝ} (h : RerunSound g accepts R answer runs B) {R' : W' → Prop} (φ : W → Option W')
    (hφ : ∀ w, R w → ∃ w', φ w = some w' ∧ R' w') :
    RerunSound g accepts R' (fun bs => (answer bs).bind φ) runs B := by
  classical
  intro σ
  refine (mean_le fun r => ind_le_ind fun ⟨hacc, hnot⟩ => ⟨hacc, ?_⟩).trans (h σ)
  rintro ⟨w, hw, hR⟩
  obtain ⟨w', hw', hR'⟩ := hφ w hR
  refine hnot ⟨w', ?_, hR'⟩
  show (answer _).bind φ = some w'
  rw [hw]
  exact hw'

open Classical in
/-- **`RerunSound` is `Verity.Security.KnowledgeSound`** for the extractor that reruns on its seed's `runs` coins and
answers `answer`, which makes exactly `runs` reruns. -/
theorem RerunSound.knowledgeSound {g : Game β} {accepts : β → Prop} {R : W → Prop} {answer : List β → Option W}
    {runs : ℕ} {B : Strategy g → ℝ} (h : RerunSound g accepts R answer runs B) :
    Security.KnowledgeSound (Statement := Unit) (Prover := Strategy g) (Seed := Fin runs → Coins g)
      (fun _ w => R w) id (fun σ c _ => play g σ c) (fun _ o => accepts o)
      (fun Ex => Ex = fun _ seed => rerunAll runs seed answer)
      (fun σ _ ev => mean (fun r : Tape g σ × (Fin runs → Tape g σ) =>
          ind ev (embed _ σ r.1, fun i => embed _ σ (r.2 i))) ≤ B σ) := by
  refine ⟨fun _ seed => rerunAll runs seed answer, rfl, fun σ x => ?_⟩
  refine (mean_le fun r => ind_le_ind fun ⟨hacc, hnot⟩ => ?_).trans (h σ)
  simp only [id, play_embed] at hacc hnot
  refine ⟨hacc, fun hw => hnot ?_⟩
  rw [extract_rerunAll]
  simp only [play_embed]
  exact hw

open Classical in
/-- **`RerunSound` from the joint bound of a game's reruns.** For a game that starts with a message `m` and continues
as `k m`: if, over `runs` independent runs of `k m` and a fresh one, the fresh run has `Acc` while the runs fail
`Good m` with probability at most `B σ` (`hjoint`), and `answer` turns every `Good` list of runs into a witness in `R`
(`hans`), then `answer` is `RerunSound` within `B`. -/
theorem rerunSound_of_joint {M : Type} (k : M → Game β) (Acc : β → Prop) (R : W → Prop)
    (Good : M → List β → Prop) (answer : List β → Option W) (runs : ℕ) (B : Strategy (Game.send M k) → ℝ)
    (hans : ∀ (σ : Strategy (Game.send M k)) (ts : Fin runs → Tape (k σ.1) σ.2),
      Good σ.1 (List.ofFn fun i => Tape.out (k σ.1) σ.2 (ts i)) →
        ∃ w, answer (List.ofFn fun i => Tape.out (k σ.1) σ.2 (ts i)) = some w ∧ R w)
    (hjoint : ∀ σ : Strategy (Game.send M k),
      expectN (k σ.1) σ.2 runs (fun bs => expect (ind fun o => Acc o ∧ ¬ Good σ.1 bs) (k σ.1) σ.2) ≤ B σ) :
    RerunSound (Game.send M k) Acc R answer runs B := by
  intro σ
  have hpt : ∀ r : Tape (Game.send M k) σ × (Fin runs → Tape (Game.send M k) σ),
      ind (fun p : β × List β => Acc p.1 ∧ ¬ ∃ w, answer p.2 = some w ∧ R w)
        (Tape.out (Game.send M k) σ r.1, List.ofFn fun i => Tape.out (Game.send M k) σ (r.2 i)) ≤
      ind (fun o : β => Acc o ∧ ¬ Good σ.1 (List.ofFn fun i => Tape.out (Game.send M k) σ (r.2 i)))
        (Tape.out (Game.send M k) σ r.1) :=
    fun r => ind_le_ind fun ⟨hacc, hnot⟩ => ⟨hacc, fun hgood => hnot (hans σ r.2 hgood)⟩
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

open Classical in
/-- **The witness an oracle decodes to**: the first padded witness of the oracle whose packed witness satisfies the
table's statement. -/
noncomputable def decodeWitness (A : Arith F K) (T : TabZK F mPts) (C₀ : Oracle F) : Option (Witness T.S.m) :=
  ((listPadded A T C₀).find? fun M => decide (T.S.Satisfies (wit A T.S T.sch M))).map fun M => wit A T.S T.sch M

omit [Fintype K] [DecidableEq K] [Inhabited D] [Inhabited Sl] in
/-- **A committed masked table decodes to a witness of its statement.** -/
theorem decodeWitness_satisfies (A : Arith F K) (T : TabZK F mPts) (C₀ : Oracle F) (h : T.Committed A C₀) :
    ∃ z, decodeWitness A T C₀ = some z ∧ T.S.Satisfies z := by
  classical
  obtain ⟨M, hM, hsat⟩ := h
  have hsome : ((listPadded A T C₀).find? fun M => decide (T.S.Satisfies (wit A T.S T.sch M))).isSome := by
    rw [List.find?_isSome]
    exact ⟨M, by simp [listPadded, hM], decide_eq_true hsat⟩
  obtain ⟨M', hM'⟩ := Option.isSome_iff_exists.1 hsome
  refine ⟨wit A T.S T.sch M', ?_,
    of_decide_eq_true (List.find?_some (p := fun M => decide (T.S.Satisfies (wit A T.S T.sch M))) hM')⟩
  show Option.map _ (List.find? _ _) = _
  rw [hM']
  rfl

/-- **The extractor's answer**: the oracle the reruns fill, decoded to a witness of the table's statement, read through
`f`. -/
noncomputable def answer (A : Arith F K) (Hs : Hashes F D Sl) (T : TabZK F mPts) {W : Type} (f : Witness T.S.m → W)
    (bs : List (List (OutZC F D Sl))) : Option W :=
  (filledOracle Hs T bs).bind fun C₀ => (decodeWitness A T C₀).map f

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
    refine rerunSound_of_joint (fun caps : Fin 1 → Cap D => sessAtZ [] [] (tabAfterZC A Hs T (caps 0)))
      (fun outs => (outs.getD 0 dfltOutZC).accepted = true) (fun C₀ => T.Committed A C₀)
      (fun caps bs => T.Committed A (extractTableZ Hs T 0 (caps 0) bs)) (filledOracle Hs T) runs _
      (fun σ ts hgood => ?_) (fun σ => maskedTable_knowledge_sound_joint A hA Hs T (σ.1 0) σ.2 runs hK)
    obtain ⟨runs', rfl⟩ : ∃ runs', runs = runs' + 1 := ⟨runs - 1, by omega⟩
    rw [List.ofFn_succ] at hgood ⊢
    have hcap : ((Tape.out (sessAtZ [] [] (tabAfterZC A Hs T (σ.1 0))) σ.2 (ts 0)).getD 0 dfltOutZC).cap₀ = σ.1 0 := by
      rw [← play_embed]
      exact Game.All.play (maskedTable_cap A Hs T (σ.1 0)) σ.2 _
    refine ⟨_, rfl, ?_⟩
    rw [hcap]
    exact hgood
  refine h.map (fun C₀ => (decodeWitness A T C₀).map f) fun C₀ hC => ?_
  obtain ⟨z, hz, hsat⟩ := decodeWitness_satisfies A T C₀ hC
  exact ⟨f z, by rw [hz]; rfl, hf z hsat⟩

open Classical in
/-- **Knowledge soundness of one compiled masked Flock table**, as `Verity.Security.KnowledgeSound`, for the extractor
`rerunAll runs seed (answer A Hs T f)`. -/
theorem knowledge_sound (A : Arith F K) (hA : A.Correct) (Hs : Hashes F D Sl) (T : TabZK F mPts) {W : Type}
    (R : W → Prop) (f : Witness T.S.m → W) (hf : ∀ z, T.S.Satisfies z → R (f z)) (runs : ℕ) (hK : 1 ≤ runs) :
    Security.KnowledgeSound (Statement := Unit) (Prover := Strategy (maskedTable A Hs T))
      (Seed := Fin runs → Coins (maskedTable A Hs T))
      (fun _ w => R w) id (fun σ c _ => play (maskedTable A Hs T) σ c)
      (fun _ outs => (outs.getD 0 dfltOutZC).accepted = true)
      (fun Ex => Ex = fun _ seed => rerunAll runs seed (answer A Hs T f))
      (fun σ _ ev => mean (fun r : Tape (maskedTable A Hs T) σ × (Fin runs → Tape (maskedTable A Hs T) σ) =>
          ind ev (embed _ σ r.1, fun i => embed _ σ (r.2 i))) ≤ knowledgeError A Hs T runs σ) :=
  (rerun_sound A hA Hs T R f hf runs hK).knowledgeSound

end FlockChain.Masked
