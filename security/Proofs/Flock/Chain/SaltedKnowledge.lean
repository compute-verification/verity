import Proofs.Flock.Chain.Salted
import Proofs.Flock.Masked.KnowledgeSound

/-!
# Knowledge soundness of one plain Flock table under a leaf scheme, for a named extractor

`RerunSound` at the salted game `PlainTable.gameL`: the extractor is named, and it is the one the bound is about.

* **The extractor's answer** (`answerL`): from the reruns' outputs, the level-0 table their openings fill under the
  cap the first carries, each opening verified from its row's leaf under its salt (`filledTableL`); then the first
  message a list decoder returns near that table whose packed witness satisfies the table's statement
  (`decodeWitness`), read through the caller's map `f`.
* `rerun_soundL`: `RerunSound` of the salted game for `answerL`, with `B σ = ε_know(σ, runs)`
  (`PlainTable.knowledgeErrorL`), for `runs ≥ 1`, any decoder meeting `DecodesWithin` and any relation `R` that `f`
  carries every witness of the table's statement into. `knowledge_soundL` is its `Security.KnowledgeSound`.
* **Assumptions**: `A.Correct` and the table's fields (the schedule `fast100`, `S.LinkLayout`); none on the hash or
  the leaf scheme, whose collisions enter through `adv₀L` and `ε_c⁻`'s fork terms.
-/

set_option autoImplicit false

namespace FlockChain

open FlockSoundness FlockSoundness.Model FlockSoundness.Accounting FlockSoundness.Discharge.Exec Verity Verity.Game

variable {F K : Type} [Field F] [Fintype F] [DecidableEq F] [Field K] [Fintype K] [DecidableEq K]
variable {D Sl : Type}

/-- The level-0 table the reruns' salted openings fill, under the level-0 cap the first transcript carries. -/
noncomputable def filledTableL (H : List UInt8 → D) (E : Merkle.Enc (List F) D) (Lf : Merkle.Leaf (List F) Sl D H)
    (sch : Schedule) : List (OutCL F D Sl) → Option (Oracle F)
  | [] => none
  | b :: bs => some (extractTableL H E Lf sch b.cap₀ (b :: bs))

open Classical in
/-- **The witness a level-0 table decodes to**: the first message the decoder lists near the table whose packed
witness satisfies the statement. -/
noncomputable def decodeWitness (A : Arith F K) (S : Statement) (sch : Schedule)
    (dec : Oracle F → List (Message F sch.k0 sch.level₀.logCols)) (T : Oracle F) : Option (Witness S.m) :=
  ((dec T).find? fun M => decide (S.Satisfies (wit A S sch M))).map fun M => wit A S sch M

omit [Fintype F] [DecidableEq F] [Fintype K] [DecidableEq K] in
/-- **A committed table decodes to a witness of its statement**, under any decoder meeting the list-decoding spec. -/
theorem decodeWitness_satisfies (A : Arith F K) (S : Statement) (sch : Schedule)
    (dec : Oracle F → List (Message F sch.k0 sch.level₀.logCols)) (hdec : DecodesWithin A sch dec) (T : Oracle F)
    (h : Committed A S sch T) : ∃ z, decodeWitness A S sch dec T = some z ∧ S.Satisfies z := by
  classical
  obtain ⟨M, hclose, hsat⟩ := h
  have hsome : ((dec T).find? fun M => decide (S.Satisfies (wit A S sch M))).isSome := by
    rw [List.find?_isSome]
    exact ⟨M, hdec _ M hclose, decide_eq_true hsat⟩
  obtain ⟨M', hM'⟩ := Option.isSome_iff_exists.1 hsome
  refine ⟨wit A S sch M', ?_,
    of_decide_eq_true (List.find?_some (p := fun M => decide (S.Satisfies (wit A S sch M))) hM')⟩
  show Option.map _ (List.find? _ _) = _
  rw [hM']
  rfl

/-- **The extractor's answer**: the table the reruns fill, decoded to a witness of the statement, read through `f`. -/
noncomputable def answerL (A : Arith F K) (H : List UInt8 → D) (E : Merkle.Enc (List F) D)
    (Lf : Merkle.Leaf (List F) Sl D H) (S : Statement) (sch : Schedule)
    (dec : Oracle F → List (Message F sch.k0 sch.level₀.logCols)) {W : Type} (f : Witness S.m → W)
    (bs : List (OutCL F D Sl)) : Option W :=
  (filledTableL H E Lf sch bs).bind fun T => (decodeWitness A S sch dec T).map f

omit [Fintype K] in
/-- Every output of the salted table after the level-0 cap carries that cap. -/
theorem tableCmpL_cap (A : Arith F K) (H : List UInt8 → D) (E : Merkle.Enc (List F) D)
    (Lf : Merkle.Leaf (List F) Sl D H) (S : Statement) (sch : Schedule) (hm : 13 ≤ S.m) (ptLocal mPts : ℕ)
    (cap : Cap D) :
    Game.All (fun o : OutCL F D Sl => o.cap₀ = cap) (tableCmpL A H E Lf S sch hm ptLocal mPts cap) := by
  show ∀ pts, Game.All _ _
  intro pts
  refine Game.All.bind ?_ _
  intro pend os
  rfl

variable [Inhabited D]

/-- **The salted table's extractor is knowledge sound.** For any relation `R` that `f` carries every witness of the
table's statement into, any decoder meeting the list-decoding spec and `runs ≥ 1`: over a fresh run and `runs` reruns
of any prover `σ`, the verifier accepts while `answerL` is no witness in `R` with probability at most
`ε_know(σ, runs)`. -/
theorem rerun_soundL {A : Arith F K} (hA : A.Correct) (H : List UInt8 → D) (E : Merkle.Enc (List F) D)
    (Lf : Merkle.Leaf (List F) Sl D H) (I : PlainTable A)
    (dec : Oracle F → List (Message F I.sch.k0 I.sch.level₀.logCols)) (hdec : DecodesWithin A I.sch dec) {W : Type}
    (R : W → Prop) (f : Witness I.S.m → W) (hf : ∀ z, I.S.Satisfies z → R (f z)) (runs : ℕ) (hK : 1 ≤ runs) :
    RerunSound (I.gameL H E Lf) (fun out => out.accepted = true) R (answerL A H E Lf I.S I.sch dec f) runs
      (fun σ => I.knowledgeErrorL H E Lf σ runs) := by
  have h : RerunSound (I.gameL H E Lf) (fun out => out.accepted = true) (fun T => Committed A I.S I.sch T)
      (filledTableL H E Lf I.sch) runs (fun σ => I.knowledgeErrorL H E Lf σ runs) := by
    refine rerunSound_of_joint (tableCmpL A H E Lf I.S I.sch I.hm I.ptLocal I.mPts) (fun out => out.accepted = true)
      (fun T => Committed A I.S I.sch T) (fun cap bs => Committed A I.S I.sch (extractTableL H E Lf I.sch cap bs))
      (filledTableL H E Lf I.sch) runs _ (fun σ ts hgood => ?_)
      (fun σ => table_knowledge_sound_joint_tightL hA H E Lf I σ runs hK)
    obtain ⟨runs', rfl⟩ : ∃ runs', runs = runs' + 1 := ⟨runs - 1, by omega⟩
    rw [List.ofFn_succ] at hgood ⊢
    have hcap : (Tape.out (tableCmpL A H E Lf I.S I.sch I.hm I.ptLocal I.mPts σ.1) σ.2 (ts 0)).cap₀ = σ.1 := by
      rw [← play_embed]
      exact Game.All.play (tableCmpL_cap A H E Lf I.S I.sch I.hm I.ptLocal I.mPts σ.1) σ.2 _
    refine ⟨_, rfl, ?_⟩
    rw [hcap]
    exact hgood
  refine h.map (fun T => (decodeWitness A I.S I.sch dec T).map f) fun T hT => ?_
  obtain ⟨z, hz, hsat⟩ := decodeWitness_satisfies A I.S I.sch dec hdec T hT
  exact ⟨f z, by rw [hz]; rfl, hf z hsat⟩

open Classical in
/-- **Knowledge soundness of one plain Flock table under a leaf scheme**, as `Verity.Security.KnowledgeSound`, for the
extractor `rerunAll runs seed (answerL …)`. -/
theorem knowledge_soundL {A : Arith F K} (hA : A.Correct) (H : List UInt8 → D) (E : Merkle.Enc (List F) D)
    (Lf : Merkle.Leaf (List F) Sl D H) (I : PlainTable A)
    (dec : Oracle F → List (Message F I.sch.k0 I.sch.level₀.logCols)) (hdec : DecodesWithin A I.sch dec) {W : Type}
    (R : W → Prop) (f : Witness I.S.m → W) (hf : ∀ z, I.S.Satisfies z → R (f z)) (runs : ℕ) (hK : 1 ≤ runs) :
    Security.KnowledgeSound (Statement := Unit) (Prover := Strategy (I.gameL H E Lf))
      (Seed := Fin runs → Coins (I.gameL H E Lf))
      (fun _ w => R w) id (fun σ c _ => play (I.gameL H E Lf) σ c) (fun _ out => out.accepted = true)
      (fun Ex => Ex = fun _ seed => rerunAll runs seed (answerL A H E Lf I.S I.sch dec f))
      (fun σ _ ev => mean (fun r : Tape (I.gameL H E Lf) σ × (Fin runs → Tape (I.gameL H E Lf) σ) =>
          ind ev (embed _ σ r.1, fun i => embed _ σ (r.2 i))) ≤ I.knowledgeErrorL H E Lf σ runs) :=
  (rerun_soundL hA H E Lf I dec hdec R f hf runs hK).knowledgeSound

end FlockChain
