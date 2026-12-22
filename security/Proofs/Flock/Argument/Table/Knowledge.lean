import Proofs.Flock.Argument.Table.Game
import Proofs.Flock.Argument.Table.Extract
import Proofs.Core.Game.Rerun

/-!
# Knowledge soundness of one plain Flock table

`RerunSound` (`Proofs/Core/Game/Rerun.lean`) at one table's compiled game under any leaf scheme, and any relation read off the
witnesses satisfying the table's statement. The extractor is named, and it is the one the bound is about.

* **Statement.** One table statement `S` at the schedule `fast100 S.m`, fixed with its layout (`PlainTable`).
  `Security.KnowledgeSound.family` (`Table/Family.lean`) gives one extractor over a family of statements.
* **The extractor's answer** (`answer`). From the reruns' outputs it takes the level-0 table their openings fill under
  the cap the first carries: at each position the row of the first opening that verifies from its leaf under its salt,
  and zero elsewhere (`filledTable`, `openedTable`). It lists the messages near that table with a decoder meeting the
  list-decoding spec (`DecodesWithin`; `listAll` meets it), takes the first whose packed witness satisfies the
  statement (`decodeWitness`), and reads it through the caller's map `f`.
* **The error**, for a prover `σ` and `K ≥ 1` reruns: `ε_know(σ, K) = ε_c⁻(σ) + K·adv₀(σ) + N₀/(e·K)`
  (`PlainTable.knowledgeError`), with `N₀ = 2^{l₀.logLen}` the level-0 codeword length. `knowledge_sound_joint` is
  the bound, `Extract.joint_tight` at the compiled bound for any level-0 table (`table_sound_compiled_of_tableL`).
* `rerun_sound`: `RerunSound` of the game for `answer`. `knowledge_sound` is its `Security.KnowledgeSound`, for the
  extractor `Extractor.rerunAll runs seed answer`. `answer_holds` is the step from a committed filled table to a witness.
* **The assumptions** are `A.Correct`, the table's fields (the schedule `fast100`, `S.LinkLayout`) and that the
  caller's map carries satisfying witnesses into its relation. None is on the hash or the leaf scheme, whose
  collisions enter through `adv₀` and `ε_c⁻`'s rewinding terms.
-/

set_option autoImplicit false

namespace FlockArgument

open FlockSoundness FlockSoundness.Model FlockSoundness.Accounting FlockSoundness.Discharge.Exec Verity Verity.Game

variable {F K : Type} [Field F] [Fintype F] [DecidableEq F] [Field K] [Fintype K] [DecidableEq K]
variable {D Sl : Type}

/-! ## From a level-0 table to a witness -/

/-- **The list-decoding spec**: the decoder lists every message whose encoding is within the level-0
radius of the table. -/
def DecodesWithin (A : Arith F K) (sch : Schedule)
    (dec : Oracle F → List (Message F sch.k0 sch.level₀.logCols)) : Prop :=
  ∀ T M, M ∈ closeMsgs A sch T → M ∈ dec T

open Classical in
/-- A decoder that meets the spec: every message, filtered by distance. -/
noncomputable def listAll (A : Arith F K) (sch : Schedule) (T : Oracle F) :
    List (Message F sch.k0 sch.level₀.logCols) :=
  (Finset.univ.filter fun M => M ∈ closeMsgs A sch T).toList

omit [DecidableEq F] [Fintype K] [DecidableEq K] in
theorem listAll_decodes (A : Arith F K) (sch : Schedule) : DecodesWithin A sch (listAll A sch) := by
  classical
  intro T M h
  simp [listAll, h]

open Classical in
/-- **The witness a list of candidate messages decodes to**: the packed witness of the first candidate that
satisfies the statement. -/
noncomputable def decodeWitness (A : Arith F K) (S : Statement) (sch : Schedule)
    (cands : List (Message F sch.k0 sch.level₀.logCols)) : Option (Witness S.m) :=
  (cands.find? fun M => decide (S.Satisfies (wit A S sch M))).map fun M => wit A S sch M

omit [Fintype F] [DecidableEq F] [Fintype K] [DecidableEq K] in
/-- **Candidates holding a satisfying message decode to a witness of the statement.** -/
theorem decodeWitness_satisfies (A : Arith F K) (S : Statement) (sch : Schedule)
    (cands : List (Message F sch.k0 sch.level₀.logCols)) (h : ∃ M ∈ cands, S.Satisfies (wit A S sch M)) :
    ∃ z, decodeWitness A S sch cands = some z ∧ S.Satisfies z := by
  classical
  obtain ⟨M, hmem, hsat⟩ := h
  have hsome : (cands.find? fun M => decide (S.Satisfies (wit A S sch M))).isSome := by
    rw [List.find?_isSome]
    exact ⟨M, hmem, decide_eq_true hsat⟩
  obtain ⟨M', hM'⟩ := Option.isSome_iff_exists.1 hsome
  refine ⟨wit A S sch M', ?_,
    of_decide_eq_true (List.find?_some (p := fun M => decide (S.Satisfies (wit A S sch M))) hM')⟩
  show Option.map _ (List.find? _ _) = _
  rw [hM']
  rfl

/-! ## The extractor's answer -/

/-- **The table the runs' openings fill** under the level-0 cap `cap₀`: at each level-0 position the row of the first
opening a run made there that verifies from its leaf under its salt, and zero elsewhere. -/
noncomputable def openedTable (H : List UInt8 → D) (E : Merkle.Enc (List F) D) (Lf : Merkle.Leaf (List F) Sl D H)
    (sch : Schedule) (cap₀ : Cap D) (bs : List (OutCL F D Sl)) : Oracle F :=
  tabOf (lvOf sch 0).lanes (lvOf sch 0).logLen (Extract.firstTable (op₀L H E Lf sch cap₀) (fun _ _ => 0) bs)

/-- The table the reruns' openings fill, under the level-0 cap the first transcript carries. -/
noncomputable def filledTable (H : List UInt8 → D) (E : Merkle.Enc (List F) D) (Lf : Merkle.Leaf (List F) Sl D H)
    (sch : Schedule) : List (OutCL F D Sl) → Option (Oracle F)
  | [] => none
  | b :: bs => some (openedTable H E Lf sch b.cap₀ (b :: bs))

/-- **The extractor's answer**: the table the reruns fill, decoded to a witness of the statement, read through `f`. -/
noncomputable def answer (A : Arith F K) (H : List UInt8 → D) (E : Merkle.Enc (List F) D)
    (Lf : Merkle.Leaf (List F) Sl D H) (S : Statement) (sch : Schedule)
    (dec : Oracle F → List (Message F sch.k0 sch.level₀.logCols)) {W : Type} (f : Witness S.m → W)
    (bs : List (OutCL F D Sl)) : Option W :=
  (filledTable H E Lf sch bs).bind fun T => (decodeWitness A S sch (dec T)).map f

omit [Fintype F] [DecidableEq F] [Fintype K] [DecidableEq K] in
/-- **A committed table is extracted**: if the table that a first output `b` and further outputs `bs` fill under
`b`'s cap is committed, `answer` returns a witness in any relation `f` carries the statement's witnesses into. -/
theorem answer_holds (A : Arith F K) (H : List UInt8 → D) (E : Merkle.Enc (List F) D)
    (Lf : Merkle.Leaf (List F) Sl D H) (S : Statement) (sch : Schedule)
    (dec : Oracle F → List (Message F sch.k0 sch.level₀.logCols)) (hdec : DecodesWithin A sch dec) {W : Type}
    (R : W → Prop) (f : Witness S.m → W) (hf : ∀ z, S.Satisfies z → R (f z)) (b : OutCL F D Sl)
    (bs : List (OutCL F D Sl)) (h : Committed A S sch (openedTable H E Lf sch b.cap₀ (b :: bs))) :
    ∃ w, answer A H E Lf S sch dec f (b :: bs) = some w ∧ R w := by
  obtain ⟨M, hclose, hsat⟩ := h
  obtain ⟨z, hz, hsat'⟩ := decodeWitness_satisfies A S sch _ ⟨M, hdec _ M hclose, hsat⟩
  exact ⟨f z, by simp [answer, filledTable, hz], hf z hsat'⟩

omit [Fintype K] in
/-- Every output of the table after the level-0 cap carries that cap. -/
theorem tableCmpL_cap (A : Arith F K) (H : List UInt8 → D) (E : Merkle.Enc (List F) D)
    (Lf : Merkle.Leaf (List F) Sl D H) (S : Statement) (sch : Schedule) (hm : 13 ≤ S.m) (ptLocal mPts : ℕ)
    (cap : Cap D) (out : OutCL F D Sl) (h : Reaches (tableCmpL A H E Lf S sch hm ptLocal mPts cap) out) :
    out.cap₀ = cap := by
  obtain ⟨pts, h⟩ := h
  obtain ⟨pend, -, os, rfl⟩ := reaches_bind h
  rfl

/-! ## The theorem -/

variable [Inhabited D]

open Classical in
/-- **Knowledge soundness of one plain Flock table, joint form.** For every prover `σ` of the table's game, the
probability that a fresh run accepts while the table that `reruns ≥ 1` independent reruns after the level-0 cap fill
is uncommitted is at most `ε_know(σ, reruns)`. -/
theorem knowledge_sound_joint {A : Arith F K} (hA : A.Correct) (H : List UInt8 → D) (E : Merkle.Enc (List F) D)
    (Lf : Merkle.Leaf (List F) Sl D H) (I : PlainTable A) (σ : Strategy (I.game H E Lf)) (reruns : ℕ)
    (hK : 1 ≤ reruns) :
    expectN (tableCmpL A H E Lf I.S I.sch I.hm I.ptLocal I.mPts σ.1) σ.2 reruns
        (fun bs => expect (ind fun out : OutCL F D Sl => out.accepted = true ∧
            ¬ Committed A I.S I.sch (openedTable H E Lf I.sch σ.1 bs))
          (tableCmpL A H E Lf I.S I.sch I.hm I.ptLocal I.mPts σ.1) σ.2) ≤
      I.knowledgeError H E Lf σ reruns := by
  have hcost : ∀ bs : List (OutCL F D Sl), ¬ Committed A I.S I.sch (openedTable H E Lf I.sch σ.1 bs) →
      expect (ind fun out : OutCL F D Sl => out.accepted = true)
          (tableCmpL A H E Lf I.S I.sch I.hm I.ptLocal I.mPts σ.1) σ.2 ≤
        I.epsMinus H E Lf σ +
          expect (ind fun out => ∃ p, Rewinding.Off (op₀L H E Lf I.sch σ.1)
            (Extract.firstTable (op₀L H E Lf I.sch σ.1) (fun _ _ => 0) bs) out p)
            (tableCmpL A H E Lf I.S I.sch I.hm I.ptLocal I.mPts σ.1) σ.2 := by
    intro bs hbs
    have h := table_sound_compiled_of_tableL A hA H E Lf I.S I.m I.k0 I.l₀ I.l₁ I.rest I.ext I.hsch I.hm I.ptLocal
      I.mPts I.hlay (openedTable H E Lf I.sch σ.1 bs) σ
    simp only [hbs, not_false_eq_true, and_true] at h
    unfold Off₀L openedTable at h
    rw [rowT_tabOf] at h
    exact h
  have h := Extract.joint_tight (tableCmpL A H E Lf I.S I.sch I.hm I.ptLocal I.mPts σ.1) σ.2 (op₀L H E Lf I.sch σ.1)
    (fun _ _ => 0) (fun out => out.accepted = true)
    (fun bs => Committed A I.S I.sch (openedTable H E Lf I.sch σ.1 bs)) _ (I.epsMinus_nonneg H E Lf σ) hcost
    reruns hK
  rw [Fintype.card_fin] at h
  refine h.trans (le_of_eq ?_)
  unfold PlainTable.knowledgeError adv₀L
  simp only [lvOf, List.getD_cons_zero, Nat.cast_pow, Nat.cast_ofNat]

/-- **The table's extractor is knowledge sound.** For any leaf scheme, any relation `R` that `f` carries every witness
of the table's statement into, any decoder meeting the list-decoding spec and `runs ≥ 1`: over a fresh run and `runs`
reruns of any prover `σ`, the verifier accepts while `answer` is no witness in `R` with probability at most
`ε_know(σ, runs)`. -/
theorem rerun_sound {A : Arith F K} (hA : A.Correct) (H : List UInt8 → D) (E : Merkle.Enc (List F) D)
    (Lf : Merkle.Leaf (List F) Sl D H) (I : PlainTable A)
    (dec : Oracle F → List (Message F I.sch.k0 I.sch.level₀.logCols)) (hdec : DecodesWithin A I.sch dec) {W : Type}
    (R : W → Prop) (f : Witness I.S.m → W) (hf : ∀ z, I.S.Satisfies z → R (f z)) (runs : ℕ) (hK : 1 ≤ runs) :
    RerunSound (I.game H E Lf) (fun out => out.accepted = true) R (answer A H E Lf I.S I.sch dec f) runs
      (fun σ => I.knowledgeError H E Lf σ runs) := by
  refine RerunSound.of_expectN
    (fun σ bs out => out.accepted = true ∧ ¬ Committed A I.S I.sch (openedTable H E Lf I.sch σ.1 bs))
    (fun σ seed out hacc hmiss => ?_) fun σ =>
      (expectN_send (tableCmpL A H E Lf I.S I.sch I.hm I.ptLocal I.mPts) σ runs _).trans_le <|
        knowledge_sound_joint hA H E Lf I σ runs hK
  have hgood := of_not_not fun h => hmiss ⟨hacc, h⟩
  obtain ⟨runs', rfl⟩ : ∃ runs', runs = runs' + 1 := ⟨runs - 1, by omega⟩
  rw [List.ofFn_succ] at hgood ⊢
  have hcap : (play (I.game H E Lf) σ (seed 0)).cap₀ = σ.1 :=
    tableCmpL_cap A H E Lf I.S I.sch I.hm I.ptLocal I.mPts σ.1 _ (reaches_play _ σ.2 (seed 0 σ.1))
  exact answer_holds A H E Lf I.S I.sch dec hdec R f hf _ _ (by rw [hcap]; exact hgood)

open Classical in
/-- **Knowledge soundness of one plain Flock table**, as `Verity.Security.KnowledgeSound` at a fixed statement
(`Statement := Unit`), for the extractor `Extractor.rerunAll runs seed answer`. -/
theorem knowledge_sound {A : Arith F K} (hA : A.Correct) (H : List UInt8 → D) (E : Merkle.Enc (List F) D)
    (Lf : Merkle.Leaf (List F) Sl D H) (I : PlainTable A)
    (dec : Oracle F → List (Message F I.sch.k0 I.sch.level₀.logCols)) (hdec : DecodesWithin A I.sch dec) {W : Type}
    (R : W → Prop) (f : Witness I.S.m → W) (hf : ∀ z, I.S.Satisfies z → R (f z)) (runs : ℕ) (hK : 1 ≤ runs) :
    Security.KnowledgeSound (Statement := Unit) (Prover := Strategy (I.game H E Lf))
      (Seed := Fin runs → Coins (I.game H E Lf))
      (fun _ w => R w) id (fun σ c _ => play (I.game H E Lf) σ c) (fun _ out => out.accepted = true)
      (fun Ex => Ex = fun _ seed => Security.Extractor.rerunAll runs seed (answer A H E Lf I.S I.sch dec f))
      (fun σ _ ev => prRuns (I.game H E Lf) σ runs ev ≤ I.knowledgeError H E Lf σ runs) :=
  (rerun_sound hA H E Lf I dec hdec R f hf runs hK).knowledgeSound _ rfl

end FlockArgument
