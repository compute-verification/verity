module

public import Proofs.Constructions.Flock.Table.Game
public import Proofs.Constructions.Flock.Table.Extract
public import Proofs.Core.Game.Rerun

/-!
# Knowledge soundness of one Flock table

The extractor fills a level-0 table from the openings of `K` reruns and lists the messages near it.
`knowledge_sound_joint` bounds the chance that a fresh run accepts while that table is uncommitted by
`FlockTable.knowledgeError`, over the coins of the run and the reruns. No assumption on the hash or the leaf scheme:
their collisions are terms of the error.
-/

@[expose] public section

namespace FlockArgument

open FlockSoundness FlockSoundness.Model FlockSoundness.Accounting FlockSoundness.Discharge.Exec Verity Verity.Game

variable {F K : Type} [Field F] [Fintype F] [DecidableEq F] [Field K] [Fintype K] [DecidableEq K]
variable {D Sl : Type}

/-- The list-decoding requirement: `dec` lists every message whose encoding is within the level-0 radius of the
table. -/
def DecodesWithin (A : Arith F K) (sch : Schedule)
    (dec : Oracle F → List (Message F sch.k0 sch.level₀.logCols)) : Prop :=
  ∀ T M, M ∈ closeMsgs A sch T → M ∈ dec T

open Classical in
/-- A decoder that meets the requirement: every message, filtered by distance. -/
noncomputable def listAll (A : Arith F K) (sch : Schedule) (T : Oracle F) :
    List (Message F sch.k0 sch.level₀.logCols) :=
  (Finset.univ.filter fun M => M ∈ closeMsgs A sch T).toList

omit [DecidableEq F] [Fintype K] [DecidableEq K] in
theorem listAll_decodes (A : Arith F K) (sch : Schedule) : DecodesWithin A sch (listAll A sch) := by
  classical
  intro T M h
  simp [listAll, h]

open Classical in
/-- The packed witness of the first candidate that satisfies the statement. -/
noncomputable def decodeWitness (A : Arith F K) (S : Statement) (sch : Schedule)
    (cands : List (Message F sch.k0 sch.level₀.logCols)) : Option (Witness S.m) :=
  (cands.find? fun M => decide (S.Satisfies (wit A S sch M))).map fun M => wit A S sch M

omit [Fintype F] [DecidableEq F] [Fintype K] [DecidableEq K] in
/-- If some candidate satisfies the statement, a satisfying witness is decoded. -/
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

/-- The table the runs' openings fill under the level-0 cap `cap₀`: at each position the row of the first opening that
verifies from its leaf under its salt, and zero where there is none. -/
noncomputable def openedTable (H : List UInt8 → D) (E : Merkle.Enc (List F) D) (Lf : Merkle.Leaf (List F) Sl D H)
    (sch : Schedule) (cap₀ : Cap D) (bs : List (OutCL F D Sl)) : Oracle F :=
  tabOf (lvOf sch 0).lanes (lvOf sch 0).logLen (Extract.firstTable (op₀L H E Lf sch cap₀) (fun _ _ => 0) bs)

variable [Inhabited D]

open Classical in
/-- For any prover, a fresh run accepts while the table that `reruns` independent reruns after the level-0 cap fill is
uncommitted with probability at most the knowledge error. -/
theorem knowledge_sound_joint {A : Arith F K} (hA : A.Correct) (H : List UInt8 → D) (E : Merkle.Enc (List F) D)
    (Lf : Merkle.Leaf (List F) Sl D H) (I : FlockTable A) (σ : Strategy (I.game H E Lf)) (reruns : ℕ)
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
  unfold FlockTable.knowledgeError adv₀L
  simp only [lvOf, List.getD_cons_zero, Nat.cast_pow, Nat.cast_ofNat]

end FlockArgument
