import Proofs.Flock.Soundness.Knowledge
import Proofs.Flock.Chain.Relation
import Proofs.Flock.Chain.Coins
import security.Proofs.Protocols.Embedding
import security.Definitions.Argument

/-!
# Knowledge soundness of one plain Flock table, for the circuit relation

`Verity.Security.KnowledgeSound` instantiated at one table's compiled game (`tableC`, unsalted leaves
`H(encode row)`) and the circuit relation of `Relation.lean`.

* **Statement.** One table statement `S` at the schedule `fast100 S.m`, fixed with its layout; the
  argument's statement type is `Unit`. `knowledge_sound` holds at every such statement.
* **Coins, runs, verdict.** `Coins` of the game (`Coins.lean`), the honest verifier is its coins, a run is
  `play`, and the verdict is the output's `accepted`.
* **The extractor** (`extractor`). It reruns the prover on `K` coins from its seed (`rerunAll`, exactly `K`
  reruns, `reruns_rerunAll`), reads the level-0 cap from the first transcript, fills the level-0 table
  with the first verifying opening at each position (`extractTable`), lists the messages near it with a
  decoder meeting the list-decoding spec (`DecodesWithin`), and returns the first whose packed witness
  satisfies the statement, read through the caller's map (for a circuit statement, `witness`).
* **The error**, for a prover `σ` and `K ≥ 1` reruns: `ε_c⁻(σ) + K·adv₀(σ) + N₀/(e·K)`, with
  `N₀ = 2^{l₀.logLen}` the level-0 codeword length (`table_knowledge_sound_joint_tight`). `ε_c⁻` is the
  compiled table's soundness error (oracle error, the self-clash term and the rewinding terms
  `√(2^{logLen}·queries·advR)` per level and rep) and `adv₀` the probability that two runs open one
  level-0 position differently, a SHA-512 collision through the Merkle cap; both are functions of `σ`.
* **The assumptions** of `knowledge_sound` are the deployed theorem's (`A.Correct`, the schedule `fast100`,
  `S.LinkLayout`) and that the caller's map carries satisfying witnesses into its relation;
  `knowledge_sound_embedded` discharges the latter from the circuit relation's (`CommitComputed`, `Published`,
  the layout).
-/

set_option autoImplicit false

namespace FlockChain

open FlockSoundness FlockSoundness.Model FlockSoundness.Accounting Verity Verity.Game Spot.Sampling

/-! ## Rerunning on chosen coins -/

/-- Rerun on each of `K` coins in order, then answer from the transcripts in that order. -/
def rerunAll {Co T W : Type} : (K : ℕ) → (Fin K → Co) → (List T → Option W) → Security.Extractor Co T W
  | 0, _, f => .output (f [])
  | K + 1, cs, f => .rerun (cs 0) fun t => rerunAll K (fun i => cs i.succ) fun ts => f (t :: ts)

theorem extract_rerunAll {Co T W : Type} (oracle : Co → T) : ∀ (K : ℕ) (cs : Fin K → Co) (f : List T → Option W),
    (rerunAll K cs f).extract oracle = f (List.ofFn fun i => oracle (cs i))
  | 0, _, _ => rfl
  | K + 1, cs, f => by
      simp only [rerunAll, Security.Extractor.extract, List.ofFn_succ]
      exact extract_rerunAll oracle K _ _

theorem reruns_rerunAll {Co T W : Type} (oracle : Co → T) : ∀ (K : ℕ) (cs : Fin K → Co) (f : List T → Option W),
    (rerunAll K cs f).reruns oracle = K
  | 0, _, _ => rfl
  | K + 1, cs, f => by
      simp only [rerunAll, Security.Extractor.reruns]
      rw [reruns_rerunAll oracle K]

/-! ## The extractor -/

variable {F K : Type} [Field F] [Fintype F] [DecidableEq F] [Field K] [Fintype K] [DecidableEq K]
variable {D : Type}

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

variable {S : Statement}

open Classical in
/-- **The extractor's answer** from its transcripts: the level-0 table its openings fill, under the cap
the first transcript carries, decoded, and the first candidate whose packed witness satisfies the
statement, read through `f`. -/
noncomputable def answer (A : Arith F K) (H : List UInt8 → D) (E : Merkle.Enc (List F) D) (sch : Schedule)
    (dec : Oracle F → List (Message F sch.k0 sch.level₀.logCols)) {W : Type} (f : Witness S.m → W) :
    List (OutC F D) → Option W
  | [] => none
  | b :: bs => ((dec (extractTable H E sch b.cap₀ (b :: bs))).find? fun M => decide (S.Satisfies (wit A S sch M))).map
      fun M => f (wit A S sch M)

/-- **The extractor**: `K` reruns on the seed's coins, then `answer`. -/
noncomputable def extractor (A : Arith F K) (H : List UInt8 → D) (E : Merkle.Enc (List F) D) (sch : Schedule)
    (dec : Oracle F → List (Message F sch.k0 sch.level₀.logCols)) {W Co : Type} (f : Witness S.m → W) (Kr : ℕ) :
    Unit → (Fin Kr → Co) → Security.Extractor Co (OutC F D) W :=
  fun _ seed => rerunAll Kr seed (answer A H E sch dec f)

omit [Fintype F] [DecidableEq F] [Fintype K] [DecidableEq K] in
/-- **A committed table is extracted**: if the table the transcripts fill is committed, `answer` returns `f`
of a witness satisfying the table's statement. -/
theorem answer_holds (A : Arith F K) (H : List UInt8 → D) (E : Merkle.Enc (List F) D) (sch : Schedule)
    (dec : Oracle F → List (Message F sch.k0 sch.level₀.logCols)) (hdec : DecodesWithin A sch dec)
    {W : Type} (f : Witness S.m → W)
    (b : OutC F D) (bs : List (OutC F D)) (h : Committed A S sch (extractTable H E sch b.cap₀ (b :: bs))) :
    ∃ z, S.Satisfies z ∧ answer A H E sch dec f (b :: bs) = some (f z) := by
  classical
  obtain ⟨M, hclose, hsat⟩ := h
  have hsome : ((dec (extractTable H E sch b.cap₀ (b :: bs))).find?
      fun M => decide (S.Satisfies (wit A S sch M))).isSome := by
    rw [List.find?_isSome]
    exact ⟨M, hdec _ M hclose, decide_eq_true hsat⟩
  obtain ⟨M', hM'⟩ := Option.isSome_iff_exists.1 hsome
  have hsat' : S.Satisfies (wit A S sch M') :=
    of_decide_eq_true (List.find?_some (p := fun M => decide (S.Satisfies (wit A S sch M))) hM')
  refine ⟨wit A S sch M', hsat', ?_⟩
  show Option.map _ (List.find? _ _) = _
  rw [hM']
  rfl

/-! ## The theorem -/

variable [Inhabited D]

omit [Fintype K] [Inhabited D] in
/-- Every output of the table after the level-0 cap carries that cap. -/
theorem tableCmp_cap (A : Arith F K) (H : List UInt8 → D) (E : Merkle.Enc (List F) D) (S : Statement) (sch : Schedule)
    (hm : 13 ≤ S.m) (ptLocal mPts : ℕ) (cap : Cap D) :
    Game.All (fun o : OutC F D => o.cap₀ = cap) (tableCmp A H E S sch hm ptLocal mPts cap) := by
  show ∀ pts, Game.All _ _
  intro pts
  refine Game.All.bind ?_ _
  intro pend o
  rfl

open Classical in
/-- **Knowledge soundness of one plain Flock table.** For every prover `σ` of the compiled table game, over
uniform fresh coins and a uniform seed of `K ≥ 1` coin vectors, the event that the honest verifier accepts and
the extractor returns no witness in `R` has probability at most `ε_c⁻(σ) + K·adv₀(σ) + N₀/(e·K)`, for any
relation `R` that a map `f` carries every witness satisfying the table's statement into; the extractor makes
exactly `K` reruns and returns `f` of a satisfying witness. `knowledge_sound_embedded` is a circuit statement
read inside the lowered one, and `knowledge_sound_table` (`Executable.lean`) the executable's statement. -/
theorem knowledge_sound (A : Arith F K) (hA : A.Correct) (H : List UInt8 → D) (E : Merkle.Enc (List F) D)
    (S : Statement) (m k0 : ℕ) (l₀ l₁ : Level) (rest : List Level) (ext : ℕ)
    (hsch : fast100 S.m = some ⟨m, k0, l₀ :: l₁ :: rest, ext⟩) (hm : 13 ≤ S.m) (ptLocal mPts : ℕ)
    (hlay : S.LinkLayout ptLocal mPts)
    (dec : Oracle F → List (Message F k0 l₀.logCols))
    (hdec : DecodesWithin A ⟨m, k0, l₀ :: l₁ :: rest, ext⟩ dec) {W : Type} (R : W → Prop)
    (f : Witness S.m → W) (hf : ∀ z, S.Satisfies z → R (f z))
    (Kr : ℕ) (hK : 1 ≤ Kr) :
    Security.KnowledgeSound (Statement := Unit)
      (Prover := Strategy (tableC A H E S ⟨m, k0, l₀ :: l₁ :: rest, ext⟩ hm ptLocal mPts))
      (Seed := Fin Kr → Coins (tableC A H E S ⟨m, k0, l₀ :: l₁ :: rest, ext⟩ hm ptLocal mPts))
      (fun _ w => R w) id
      (fun σ c _ => play (tableC A H E S ⟨m, k0, l₀ :: l₁ :: rest, ext⟩ hm ptLocal mPts) σ c)
      (fun _ out => out.accepted = true)
      (fun Ex => ∀ x seed oracle, (Ex x seed).reruns oracle = Kr)
      (fun σ _ ev => mean (fun r : Tape (tableC A H E S ⟨m, k0, l₀ :: l₁ :: rest, ext⟩ hm ptLocal mPts) σ ×
          (Fin Kr → Tape (tableC A H E S ⟨m, k0, l₀ :: l₁ :: rest, ext⟩ hm ptLocal mPts) σ) =>
            ind ev (embed _ σ r.1, fun i => embed _ σ (r.2 i))) ≤
        epsCminus A H E S m k0 l₀ l₁ rest ext (fast100_shape S.m _ hsch).2.1 hm ptLocal mPts σ +
          (Kr * adv₀ A H E S ⟨m, k0, l₀ :: l₁ :: rest, ext⟩ hm ptLocal mPts σ +
            2 ^ l₀.logLen / (Real.exp 1 * Kr))) := by
  set sch : Schedule := ⟨m, k0, l₀ :: l₁ :: rest, ext⟩ with hsch_def
  set g := tableC A H E S sch hm ptLocal mPts with hg
  refine ⟨extractor A H E sch dec f Kr, fun x seed oracle => reruns_rerunAll _ _ _ _, fun σ x => ?_⟩
  -- the event is inside the deployed theorem's event, run by run
  have hpt : ∀ r : Tape g σ × (Fin Kr → Tape g σ),
      ind (fun r : Coins g × (Fin Kr → Coins g) =>
          (play g σ (id r.1)).accepted = true ∧
            ¬∃ w', (extractor A H E sch dec f Kr x r.2).extract (fun c => play g σ (id c)) = some w' ∧
              R w')
        (embed g σ r.1, fun i => embed g σ (r.2 i)) ≤
      ind (fun out : OutC F D => out.accepted = true ∧
          ¬ Committed A S sch (extractTable H E sch σ.1 (List.ofFn fun i => Tape.out g σ (r.2 i))))
        (Tape.out g σ r.1) := by
    intro r
    refine ind_le_ind fun ⟨hacc, hnot⟩ => ?_
    simp only [id, play_embed] at hacc hnot
    refine ⟨hacc, fun hcom => hnot ?_⟩
    show ∃ w', (rerunAll Kr _ _).extract _ = some w' ∧ _
    rw [extract_rerunAll]
    simp only [play_embed]
    obtain ⟨Kr', rfl⟩ : ∃ Kr', Kr = Kr' + 1 := ⟨Kr - 1, by omega⟩
    rw [List.ofFn_succ] at hcom ⊢
    have hcap : (Tape.out g σ (r.2 0)).cap₀ = σ.1 := by
      rw [← play_embed]
      exact Game.All.play (tableCmp_cap A H E S sch hm ptLocal mPts σ.1) σ.2 _
    rw [← hcap] at hcom
    obtain ⟨z, hz, hw⟩ := answer_holds A H E sch dec hdec f _ _ hcom
    exact ⟨f z, hw, hf z hz⟩
  refine (mean_le hpt).trans ?_
  have hdep := table_knowledge_sound_joint_tight A hA H E S m k0 l₀ l₁ rest ext hsch hm ptLocal mPts hlay σ Kr hK
  have e1 := expectN_eq_mean (tableCmp A H E S sch hm ptLocal mPts σ.1) σ.2 Kr fun bs =>
    expect (ind fun out : OutC F D => out.accepted = true ∧ ¬ Committed A S sch (extractTable H E sch σ.1 bs)) g σ
  refine le_of_eq_of_le (Eq.trans ?_ e1.symm) hdep
  rw [mean_prod_right]
  refine mean_congr fun ts => ?_
  rw [expect_eq_mean]
  rfl

open Classical in
/-- **Knowledge soundness for a statement read inside the lowered one**: a caller's statement `s` about its
own circuit `D` under the same commitment (a selected block, its ports in its order), embedded in the
lowered statement. Accepting while extraction yields no witness with `s.Holds` has the same bound. -/
theorem knowledge_sound_embedded (A : Arith F K) (hA : A.Correct) (H : List UInt8 → D) (E : Merkle.Enc (List F) D)
    (S : Statement) (m k0 : ℕ) (l₀ l₁ : Level) (rest : List Level) (ext : ℕ)
    (hsch : fast100 S.m = some ⟨m, k0, l₀ :: l₁ :: rest, ext⟩) (hm : 13 ≤ S.m) (ptLocal mPts : ℕ)
    (hlay : S.LinkLayout ptLocal mPts) {C : Boolean.Circuit} {n : ℕ} {P : Partition C n} {Blind : Type} {width : ℕ}
    (L : Layout S P) (Q : PortGates C Blind width)
    (commit : Security.Commitment Blind width) (hC : CommitComputed Q commit) (hpub : Published L Q)
    (hout : ∀ i k, Q.digest i k ∈ C.outputs)
    (dec : Oracle F → List (Message F k0 l₀.logCols))
    (hdec : DecodesWithin A ⟨m, k0, l₀ :: l₁ :: rest, ext⟩ dec)
    {Op : ℕ → Type} {Dc : CircuitDescription Op} (eval : ∀ {n}, Op n → Bits n → Bool)
    (s : Security.CircuitStatement Dc commit) (e : Security.Embedding s (statement Q commit) eval BoolOp.eval)
    (Kr : ℕ) (hK : 1 ≤ Kr) :
    Security.KnowledgeSound (Statement := Unit)
      (Prover := Strategy (tableC A H E S ⟨m, k0, l₀ :: l₁ :: rest, ext⟩ hm ptLocal mPts))
      (Seed := Fin Kr → Coins (tableC A H E S ⟨m, k0, l₀ :: l₁ :: rest, ext⟩ hm ptLocal mPts))
      (fun _ w => s.Holds eval w) id
      (fun σ c _ => play (tableC A H E S ⟨m, k0, l₀ :: l₁ :: rest, ext⟩ hm ptLocal mPts) σ c)
      (fun _ out => out.accepted = true)
      (fun Ex => ∀ x seed oracle, (Ex x seed).reruns oracle = Kr)
      (fun σ _ ev => mean (fun r : Tape (tableC A H E S ⟨m, k0, l₀ :: l₁ :: rest, ext⟩ hm ptLocal mPts) σ ×
          (Fin Kr → Tape (tableC A H E S ⟨m, k0, l₀ :: l₁ :: rest, ext⟩ hm ptLocal mPts) σ) =>
            ind ev (embed _ σ r.1, fun i => embed _ σ (r.2 i))) ≤
        epsCminus A H E S m k0 l₀ l₁ rest ext (fast100_shape S.m _ hsch).2.1 hm ptLocal mPts σ +
          (Kr * adv₀ A H E S ⟨m, k0, l₀ :: l₁ :: rest, ext⟩ hm ptLocal mPts σ +
            2 ^ l₀.logLen / (Real.exp 1 * Kr))) :=
  knowledge_sound A hA H E S m k0 l₀ l₁ rest ext hsch hm ptLocal mPts hlay dec hdec
    (fun w => s.Holds eval w) (fun z => e.witness (witness L Q commit z))
    (fun _ hz => e.holds (holds_of_satisfies L Q commit hC hpub hout hz)) Kr hK
