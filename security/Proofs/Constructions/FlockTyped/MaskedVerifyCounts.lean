module

public import Proofs.Constructions.FlockTyped.MaskedVerifyConverse

/-! **The coin counts a masked repetition's frames ask for** (`maskedFrames_sizes`), and what the typed masked
verifier's framing test gives: the stream's coins have the three phases', the masked opening's and the inner argument's
counts (`counts_of_framed`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open FlockSoundness FlockSoundness.Refine FlockSoundness.Discharge.Exec FlockSoundness.Discharge.ZkExec Verity
open _root_.Flock (F128 Stmt Setup StreamRec Round)
open _root_.Flock.Zk (ZkProof)

/-- Level zero has two extra draws for the blinding pair. -/
theorem hiddenFrames_sizes (sch : _root_.Flock.Schedule) (T : F128) (cap : Array ByteArray)
    (p : _root_.Flock.LigeritoProof) (z : _root_.Flock.Zk.Level0Msgs)
    (hn : sch.n ≠ 0) (k0 : 1 ≤ sch.k0)
    (hq : ∀ l < sch.levels.size, (sch.levels.getD l default).q ≠ 0) (two : 2 ≤ sch.levels.size) :
    sizes (ligFramesZ sch T cap p z) = hiddenSizes sch := by
  have h0 := hq 0 (by omega)
  have lanes : List.replicate sch.k0 2 = List.replicate (sch.k0 - 1) 2 ++ [2] := by
    obtain ⟨j, hj⟩ : ∃ j, sch.k0 = j + 1 := ⟨sch.k0 - 1, by omega⟩
    rw [hj, List.replicate_succ', Nat.add_sub_cancel]
  simp only [ligFramesZ, hiddenSizes, introFr, queryFr, querySizes, kFr, capFr, l0Fr, sizes_append,
    sizes_flatMap, sizes_chFr, List.cons_append, List.nil_append, sizes, hn, h0, ne_eq, not_false_eq_true,
    ite_true, Nat.add_one_ne_zero, List.append_assoc, levelFrames_sizes sch p hq two, lanes]

/-- **A masked repetition's frames squeeze** the three phases' counts, the masked opening's and the inner argument's. -/
theorem maskedFrames_sizes (st : Stmt) {sch : _root_.Flock.Schedule} {tPad : ℕ}
    (hsch : _root_.Flock.Zk.schedule st.wideLeaf st.m = .ok (sch, tPad)) (dom : ByteArray) (n : ℕ) (two : 2 ≤ n)
    (zp : ZkProof) (T : F128) :
    sizes (repFramesZ (Setup.ofCircuit st) sch dom n zp T) =
      phaseSizes st.m st.c.kLog n ++ (hiddenSizes sch ++ [1, 10, 1, innerQueries]) := by
  obtain ⟨lo, _, m, k0, _, dim, _, _, levels⟩ := zk_schedule_seams _ _ _ _ hsch
  have hq : ∀ l < sch.levels.size, (sch.levels.getD l default).q ≠ 0 := by
    intro l hl
    simp only [Array.getD, hl, dite_true]
    exact (levels _ (Array.getElem_mem hl)).2.1.ne'
  have hn : sch.n ≠ 0 := by rw [dim.1, m]; omega
  have front := phases_sizes st.m st.c.kLog n (Setup.ofCircuit st).digest
    (zp.proof.cap.foldl (· ++ ·) ByteArray.empty) zp.proof.zerocheck zp.proof.lincheck zp.proof.ringSwitches
    (by omega) (by omega)
  rw [← front]
  have head : ∀ digest cap, sizes (zcHeadZ digest cap zp.inner.root ++ zcTailZ st.m zp.proof.zerocheck) =
      sizes (zcFrames st.m digest cap zp.proof.zerocheck) := by intros; rfl
  have inner : sizes (innerFr zp.inner zp.proof.zerocheck.finalC 10) = [1, 10, 1, innerQueries] := rfl
  have skip : ∀ fs, sizes (Frame.dom dom :: fs) = sizes fs := fun _ => rfl
  rw [repFramesZ, skip, restFramesZ]
  simp only [sizes_append, ← head, hiddenFrames_sizes sch _ _ _ _ hn k0 hq dim.2.1, inner, List.append_assoc]
  rfl

theorem hiddenSizes_length {m : ℕ} {sch : _root_.Flock.Schedule} {tPad : ℕ}
    (hs : _root_.Flock.Zk.schedule false m = .ok (sch, tPad)) (k : ℕ) : k + (hiddenSizes sch).length = hiddenEnd m k := by
  obtain ⟨low, high, -⟩ := zk_schedule_seams _ _ _ _ hs
  rw [(hiddenEnd_le (k := k) low high).2, (hiddenSizes_counts low high hs).2]

section statement
variable (st : Stmt) (h : StmtWF st) (wf : RegionsWF st)

/-- **The framing test's counts**: the stream's coins have the counts each piece asks for, its rounds end with the inner
    argument's, and every round answers its chunk of the frames. -/
theorem counts_of_framed (narrow : st.wideLeaf = false)
    (sch : _root_.Flock.Schedule) (tPad : ℕ) (hsch : _root_.Flock.Zk.schedule st.wideLeaf st.m = .ok (sch, tPad))
    (zp : ZkProof) (r : ℕ) (s : StreamRec)
    (framed : maskedFramed st sch (constraintsOf st h wf) zp r s = true) :
    let S := constraintsOf st h wf
    let κ := s.rounds.map (·.coins)
    let fs := maskedFrames st sch S zp r s.rounds
    PhaseCoins st.m st.c.kLog S.claims κ 0 ∧ HiddenAnswered S.m κ (openingStart S) ∧
      ((κ[innerStart S]!).size = 1 ∧ (κ[innerStart S + 1]!).size = 10 ∧ (κ[innerStart S + 2]!).size = 1 ∧
        (κ[innerStart S + 3]!).size = innerQueries) ∧ innerStart S + 4 = s.rounds.size ∧
      (chunks fs).1.length = s.rounds.size ∧
      ∀ j < s.rounds.size, (s.rounds[j]!).answers ⟨(encs ((chunks fs).1.getD j [])).toArray⟩ := by
  intro S κ fs
  have m : S.m = st.m := constraintsOf_m st h wf
  have kl : S.kLog = st.c.kLog := rfl
  obtain ⟨low, high, -⟩ := zk_schedule_seams _ _ _ _ hsch
  unfold maskedFramed at framed
  dsimp only at framed
  simp only [Bool.and_eq_true, beq_iff_eq, List.all_eq_true, List.mem_range, decide_eq_true_eq] at framed
  obtain ⟨⟨hs, len⟩, answers⟩ := framed
  have sz : sizes fs = phaseSizes st.m st.c.kLog S.claims ++ (hiddenSizes sch ++ [1, 10, 1, innerQueries]) :=
    maskedFrames_sizes st hsch _ _ (by unfold Constraints.claims; omega) _ _
  have all : κ.toList.map (·.size) = sizes fs := hs
  rw [sz] at all
  have sized : Sized κ 0 (phaseSizes st.m st.c.kLog S.claims ++ (hiddenSizes sch ++ [1, 10, 1, innerQueries])) := fun i hi => by
    rw [← all] at hi ⊢
    have hi' : i < κ.size := by simpa using hi
    rw [Nat.zero_add, getElem!_pos _ i hi', List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem hi]
    simp
  have pl : 0 + (phaseSizes st.m st.c.kLog S.claims).length = openingStart S := by
    simp only [phaseSizes, openingStart, m, kl, List.length_append, List.length_cons, List.length_nil, List.length_replicate]
    omega
  have hidden := sized.right
  rw [pl] at hidden
  have hs' : _root_.Flock.Zk.schedule false S.m = .ok (sch, tPad) := by rw [m, ← narrow]; exact hsch
  have inner := hidden.right
  rw [hiddenSizes_length hs' (openingStart S)] at inner
  have total : κ.size = innerStart S + 4 := by
    have := congrArg List.length all
    simp only [List.length_map, Array.length_toList, List.length_append, List.length_cons, List.length_nil] at this
    have h₂ := hiddenSizes_length hs' (openingStart S)
    unfold innerStart
    omega
  refine ⟨phaseCoins_of_sized sized.left, hiddenAnswered_of_sized (by rw [m]; exact low) (by rw [m]; exact high) hs' hidden.left, ⟨inner.at (i := 0) (by simp) rfl,
    inner.at (i := 1) (by simp) rfl, inner.at (i := 2) (by simp) rfl, inner.at (i := 3) (by simp) rfl⟩, ?_, len, answers⟩
  rw [← total]; simp [κ]

end statement

end Constructions.FlockTyped.Deployed
