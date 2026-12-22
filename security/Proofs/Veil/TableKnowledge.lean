module

public import Proofs.Flock.Soundness.Discharge.ZkLink.SessionZ

/-!
# Knowledge soundness of one compiled masked Flock table, joint form with plain reruns

The compiled masked table (`tableZC`) is the one-table compiled session `sessionZC A Hs [T]`, game for game
(`sessionZC_single`): `Commit` sends its witness cap, then one link-point sample, then the table's two compiled reps and
openings. It is written with the continuation the session lemmas read, the session with the table at position `0` and
nothing beside it, so every lemma of the session at a position applies and no second definition of the protocol is
made.

* `session_knowledge_sound_joint_tightZ`: at any position of a compiled masked session and any acceptance event that
  implies the tables up to it accept, the probability that a fresh run accepts while the table extracted from `K ≥ 1`
  plain reruns after `Commit` is uncommitted is at most `ε_c⁻ + K·adv₀ + N₀/(e·K)`: `epsSZ` (the table's bound, the
  fork terms of its reps' level caps, pads roots and `τ` commitments, and the self-clash), `adv₀SZ` (two runs open a
  level-0 position differently) and `N₀ = 2^{logLen₀}`. It is `table_knowledge_sound_joint_tight`'s argument: the
  compiled bound for any level-0 oracle (`session_sound_of_table_accZ`), the fresh run's independence, and the generic
  extraction lemmas (`Extract.joint_of_fixed`, `Extract.expect_off_firstTable_le'`).
* `tableZ_knowledge_sound_joint_tight`: the same for `tableZC` after its cap.
-/

@[expose] public section

namespace FlockSoundness.Discharge.ZkLink

open Game Model Accounting ZkSession
open scoped ENNReal

variable {F K : Type} [Field F] [Fintype F] [DecidableEq F] [Field K] [Fintype K] [DecidableEq K] {mPts : ℕ}
variable {D Sl : Type} [Inhabited D] [Inhabited Sl]

/-- **The compiled masked table**: `Commit` sends the witness cap, then the session with the table at position `0`
alone. It is the compiled session of the one table `T` (`sessionZC_single`). -/
noncomputable def tableZC (A : Arith F K) (Hs : Hashes F D Sl) (T : TabZK F mPts) : Game (List (OutZC F D Sl)) :=
  Game.send (Fin 1 → Cap D) fun caps => sessAtZ [] [] (tabAfterZC A Hs T (caps 0))

omit [Fintype K] [Inhabited D] [Inhabited Sl] in
/-- **The compiled masked table is the one-table compiled session**, game for game. -/
theorem sessionZC_single (A : Arith F K) (Hs : Hashes F D Sl) (T : TabZK F mPts) :
    sessionZC A Hs [T] = tableZC A Hs T := by
  unfold sessionZC tableZC
  congr 1

open Classical in
/-- **Knowledge soundness of a compiled masked table in a session, joint form.** For an event `Acc` of the session's
outputs that implies the table and every table before it accept, and every strategy after `Commit`: the probability
that a fresh run has `Acc` while the table extracted from `K ≥ 1` independent reruns is uncommitted is at most
`ε_c⁻ + K·adv₀ + N₀/(e·K)`. -/
theorem session_knowledge_sound_joint_tightZ (A : Arith F K) (hA : A.Correct) (Hs : Hashes F D Sl)
    (T : TabZK F mPts) (pre post : List ((Fin 2 → Fin mPts → F) → Game (OutZC F D Sl))) (cap₀ : Cap D)
    (Acc : List (OutZC F D Sl) → Prop) (hAcc : ∀ outs, Acc outs → AccUpTo pre.length outs)
    (σ : Strategy (sessAtZ pre post (tabAfterZC A Hs T cap₀))) (Kr : ℕ) (hK : 1 ≤ Kr) :
    expectN (sessAtZ pre post (tabAfterZC A Hs T cap₀)) σ Kr
        (fun bs => expect (ind fun outs : List (OutZC F D Sl) => Acc outs ∧
            ¬ T.Committed A (extractTableZ Hs T pre.length cap₀ bs))
          (sessAtZ pre post (tabAfterZC A Hs T cap₀)) σ) ≤
      epsSZ A Hs T pre post cap₀ σ +
        (Kr * adv₀SZ A Hs T pre post cap₀ σ + 2 ^ (lvOf T.sch 0).logLen / (Real.exp 1 * Kr)) := by
  set op : List (OutZC F D Sl) → Fin (2 ^ (lvOf T.sch 0).logLen) → Option (Fin (width₀ T) → F) :=
    fun outs => op₀Z Hs.H Hs.E Hs.Lf T cap₀ (outs.getD pre.length dfltOutZC) with hop
  set ε := expect (ind Acc) (sessAtZ pre post (tabAfterZC A Hs T cap₀)) σ with hεdef
  -- the cost of an uncommitted extraction: `session_sound_of_table_accZ` at the extracted oracle
  have hX : ∀ bs : List (List (OutZC F D Sl)), ¬ T.Committed A (extractTableZ Hs T pre.length cap₀ bs) →
      ε ≤ epsSZ A Hs T pre post cap₀ σ +
        expect (ind fun ω => ∃ p, Rewinding.Off op (Extract.firstTable op (fun _ _ => 0) bs) ω p) (sessAtZ pre post (tabAfterZC A Hs T cap₀)) σ := by
    intro bs hbs
    have h := session_sound_of_table_accZ A hA Hs T pre post cap₀ Acc hAcc
      (extractTableZ Hs T pre.length cap₀ bs) σ
    have e1 : (ind fun outs : List (OutZC F D Sl) => Acc outs ∧
        ¬ T.Committed A (extractTableZ Hs T pre.length cap₀ bs)) = ind Acc := by
      funext outs
      simp only [ind, hbs, not_false_eq_true, and_true]
    have e2 : (ind fun outs : List (OutZC F D Sl) => Acc outs ∧
        ∃ p, Rewinding.Off (op₀Z Hs.H Hs.E Hs.Lf T cap₀) (rowTW _ _ (extractTableZ Hs T pre.length cap₀ bs))
          (outs.getD pre.length dfltOutZC) p) =
        ind fun ω : List (OutZC F D Sl) => Acc ω ∧
          ∃ p, Rewinding.Off op (Extract.firstTable op (fun _ _ => 0) bs) ω p := by
      funext outs
      unfold extractTableZ
      rw [rowTW_tabOfW]
    rw [e1, e2] at h
    refine h.trans (add_le_add le_rfl (expect_mono (fun ω => ?_) (sessAtZ pre post (tabAfterZC A Hs T cap₀)) σ))
    by_cases hb : ∃ p, Rewinding.Off op (Extract.firstTable op (fun _ _ => 0) bs) ω p
    · simp only [ind, hb, and_true]
      split_ifs <;> norm_num
    · simp [ind, hb]
  -- a fresh run is independent of the extractor's runs: the joint probability is a product
  have hprod : ∀ bs : List (List (OutZC F D Sl)),
      expect (ind fun outs : List (OutZC F D Sl) => Acc outs ∧
          ¬ T.Committed A (extractTableZ Hs T pre.length cap₀ bs)) (sessAtZ pre post (tabAfterZC A Hs T cap₀)) σ =
        ε * ind (fun bs => ¬ T.Committed A (extractTableZ Hs T pre.length cap₀ bs)) bs := by
    intro bs
    by_cases hc : T.Committed A (extractTableZ Hs T pre.length cap₀ bs)
    · have : (ind fun outs : List (OutZC F D Sl) => Acc outs ∧
          ¬ T.Committed A (extractTableZ Hs T pre.length cap₀ bs)) = fun _ => 0 := by
        funext outs; simp [ind, hc]
      rw [this, expect_const]
      simp [ind, hc]
    · have : (ind fun outs : List (OutZC F D Sl) => Acc outs ∧
          ¬ T.Committed A (extractTableZ Hs T pre.length cap₀ bs)) = ind Acc := by
        funext outs
        simp only [ind, hc, not_false_eq_true, and_true]
      rw [this, show ind (fun bs => ¬ T.Committed A (extractTableZ Hs T pre.length cap₀ bs)) bs = 1 from by simp [ind, hc],
        mul_one]
  rw [show (fun bs : List (List (OutZC F D Sl)) => expect (ind fun outs : List (OutZC F D Sl) => Acc outs ∧
      ¬ T.Committed A (extractTableZ Hs T pre.length cap₀ bs)) (sessAtZ pre post (tabAfterZC A Hs T cap₀)) σ) =
    fun bs => ε * ind (fun bs => ¬ T.Committed A (extractTableZ Hs T pre.length cap₀ bs)) bs from funext hprod,
    expectN_const_mul]
  have hjoint := Extract.joint_of_fixed (sessAtZ pre post (tabAfterZC A Hs T cap₀)) σ
    (fun bs => expect (ind fun ω => ∃ p, Rewinding.Off op (Extract.firstTable op (fun _ _ => 0) bs) ω p) (sessAtZ pre post (tabAfterZC A Hs T cap₀)) σ)
    (fun bs => T.Committed A (extractTableZ Hs T pre.length cap₀ bs))
    (fun bs => expect_nonneg (ind_nonneg _) _ _) ε _ (epsSZ_nonneg A Hs T pre post cap₀ σ) hX Kr
  have hmass := Extract.expect_off_firstTable_le' op (fun _ _ => 0) (sessAtZ pre post (tabAfterZC A Hs T cap₀)) σ Kr hK
  rw [Fintype.card_fin] at hmass
  have hmass' : expectN (sessAtZ pre post (tabAfterZC A Hs T cap₀)) σ Kr
      (fun bs => expect (ind fun ω => ∃ p, Rewinding.Off op (Extract.firstTable op (fun _ _ => 0) bs) ω p) (sessAtZ pre post (tabAfterZC A Hs T cap₀)) σ) ≤
      Kr * adv₀SZ A Hs T pre post cap₀ σ + 2 ^ (lvOf T.sch 0).logLen / (Real.exp 1 * Kr) := by
    refine hmass.trans (le_of_eq ?_)
    rw [Nat.cast_pow, Nat.cast_ofNat]
    rfl
  linarith

open Classical in
/-- **Knowledge soundness of one compiled masked table, joint form.** For every strategy of `tableZC` after its witness
cap: a fresh run accepts while the table extracted from `K ≥ 1` reruns is uncommitted with probability at most
`ε_c⁻ + K·adv₀ + N₀/(e·K)`. -/
theorem tableZ_knowledge_sound_joint_tight (A : Arith F K) (hA : A.Correct) (Hs : Hashes F D Sl)
    (T : TabZK F mPts) (cap₀ : Cap D) (σ : Strategy (sessAtZ [] [] (tabAfterZC A Hs T cap₀))) (Kr : ℕ)
    (hK : 1 ≤ Kr) :
    expectN (sessAtZ [] [] (tabAfterZC A Hs T cap₀)) σ Kr
        (fun bs => expect (ind fun outs : List (OutZC F D Sl) => (outs.getD 0 dfltOutZC).accepted = true ∧
            ¬ T.Committed A (extractTableZ Hs T 0 cap₀ bs))
          (sessAtZ [] [] (tabAfterZC A Hs T cap₀)) σ) ≤
      epsSZ A Hs T [] [] cap₀ σ +
        (Kr * adv₀SZ A Hs T [] [] cap₀ σ + 2 ^ (lvOf T.sch 0).logLen / (Real.exp 1 * Kr)) :=
  session_knowledge_sound_joint_tightZ A hA Hs T [] [] cap₀ (fun outs => (outs.getD 0 dfltOutZC).accepted = true)
    (fun outs h i hi => by rw [Nat.le_zero.1 hi]; exact h) σ Kr hK

end FlockSoundness.Discharge.ZkLink
