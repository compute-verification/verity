module

public import Proofs.Constructions.FlockTyped.DeployedHiddenCheck

/-! **The forward direction of masked Flock's opening** (`hidden_check_forward`): when the deployed `Flock.Zk.ligerito`
accepts, the proof has the masked shape, the typed `checkHidden` on the deployed readings holds its last equation and
returns true, and the deployed record is `hiddenRec`. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open _root_.Flock (F128 F256 LigeritoProof Round LState Transcript Poly MerkleScheme)
open FlockSoundness.Refine

/-- `last_holds` on the final check's facts rather than its run: the original point's length and the passed sum. -/
theorem last_holds_of (p : LigeritoProof) (basisAtD : Array F256 → ℕ → Array F256) (n ext : ℕ) (b : ℕ → F128)
    (hbasis : ∀ (initial : List (Wide F128)) (levels : List (List (Wide F128))),
      (origT initial levels).length + ext = n →
      (basisAtD (FlockSoundness.Refine.origE (wides initial) (levelArrays levels)) ext).size = 2 ^ ext ∧
        ∀ y < 2 ^ ext, (basisAtD (FlockSoundness.Refine.origE (wides initial) (levelArrays levels)) ext)[y]! =
          wide (Constructions.FlockTyped.basisAt n b (origT initial levels ++ bitsT ext y)))
    (small : n < 64) (initial : List (Wide F128)) (s : Carried F128 F128) (st : LState)
    (hs : st.s = wide s.claim.1) (hoods : st.oods = (s.samples.map oodCtx).toArray)
    (hconss : st.conss = (s.cons.map consCtx).toArray)
    (batching : ∀ cs ∈ s.cons, cs.positions.length ≤ 2 ^ cs.alpha.length)
    (hsz : (origE (wides initial) (levelArrays s.levels)).size + ext = n)
    (hlhs : lhsE p.finalProof.yr ext (resE basisAtD n (wides initial) (levelArrays s.levels) ext st) = st.s) :
    Hold (lastEquation ext (residual omega n ext b initial s.levels s.samples s.cons) p.finalProof.yr.toList
      s.claim.1) := by
  rw [origE_eq, wides_size] at hsz
  obtain ⟨width, basis⟩ := hbasis initial s.levels hsz
  exact (lastEquation_deployed ext _ _ (residual_deployed basisAtD n ext b initial s.levels s.samples s.cons st
    hoods hconss small batching width basis) _ _).mpr (hlhs.trans hs)

/-- The typed fold and its last level keep the samples they start from. -/
theorem samples_extend (m : ℕ) (word : F128 → Word) (p : LigeritoProof) (rs : Array Round) (k : ℕ) :
    ∀ (L : List ℕ) (a : Carried F128 F128 × List (List ByteArray) × List (List ℕ)),
      ∃ rest, (lastT m word p rs k (L.foldl (stepT m word p rs k) a).1).1.samples = a.1.samples ++ rest
  | [], a => ⟨_, by simp only [List.foldl_nil, lastT, query]; exact (List.append_nil _).symm⟩
  | l :: L, a => by
    obtain ⟨rest, hX⟩ := samples_extend m word p rs k L (stepT m word p rs k a l)
    refine ⟨[⟨(coinsAt rs (startAt m k l + (levelAt m l).lanes)).toList,
      oneAt rs (startAt m k l + (levelAt m l).lanes + 1), some l⟩,
      ⟨(coinsAt rs (startAt m k l + (levelAt m l).lanes + 2)).toList,
      oneAt rs (startAt m k l + (levelAt m l).lanes + 3), some l⟩] ++ rest, ?_⟩
    rw [List.foldl_cons, hX]
    simp only [stepT]
    rw [level_eq packing.pack _ l _ _ _ _ _ _ _ _ _ _ _ _ _ rfl rfl]
    simp

section run
variable {ms : MerkleScheme} {word : F128 → Word} {leaf : List Word → List Bool → ByteArray}

/-- **The forward direction of masked Flock's opening**: for 25 ≤ m ≤ 35 and a deployed schedule that is the typed
masked one, when the deployed `Flock.Zk.ligerito` accepts any prover's proof and level 0's hiding messages on a record
whose rounds are well formed, with the deployed basis the typed one wherever the last weight reads it (`hbasis`), the
proof has the masked shape, the typed `checkHidden` on the deployed readings holds its last equation and returns
true, the deployed record is `hiddenRec`, and the run ends at `hiddenEnd` on the same rounds. -/
theorem hidden_check_forward (hh : Hashes ms word leaf) (salted : ms.saltBytes ≠ 0)
    (hpw : ∀ x, packing.pack (word x) = x) (S : Constraints) (low : 25 ≤ S.m) (high : S.m ≤ 35)
    (sch : _root_.Flock.Schedule) (tPad : ℕ) (hH : HiddenMatches S.m sch tPad)
    (b : Batched F128 (Affine F128 (padCount S)) S) (T : F128) (cap : Array ByteArray) (p : LigeritoProof)
    (basisAtD : Array F256 → ℕ → Array F256)
    (hbasis : ∀ (initial : List (Wide F128)) (levels : List (List (Wide F128))),
      (origT initial levels).length + lastCols S.m = S.m - 7 →
      (basisAtD (FlockSoundness.Refine.origE (wides initial) (levelArrays levels)) (lastCols S.m)).size =
          2 ^ lastCols S.m ∧
        ∀ y < 2 ^ lastCols S.m,
          (basisAtD (FlockSoundness.Refine.origE (wides initial) (levelArrays levels)) (lastCols S.m))[y]! =
            wide (Constructions.FlockTyped.basisAt (S.m - 7)
              (fun y => if h : y < 2 ^ (S.m - 7) then b.basis[y] else 0)
              (origT initial levels ++ bitsT (lastCols S.m) y)))
    (zl : _root_.Flock.Zk.Level0) (htp : zl.tPad = tPad) {t t' : Transcript} {rec : _root_.Flock.Zk.L0Rec}
    (hwf : RoundsWF t.rounds) (h : _root_.Flock.Zk.ligerito ms sch T cap p basisAtD zl t = .ok (rec, t')) :
    let v := checkHidden omega packing.pack (fun c : F128 => c.lo.toNat) _root_.Flock.Zk.PAD_C ms.node leaf
      (8 * ms.saltBytes) S zl.rep cap.toList b
      ((hiddenResponse S.m p zl.msgs).over (S := S) (fun s x => Affine.received x s.index) Affine.clear)
      (hiddenCoins S.m t.rounds t.k) (hiddenOpenings S.m word p)
    HiddenShape S.m cap p zl.msgs ∧ Hold v.2.1 ∧ v.2.2 = true ∧ rec = hiddenRec S.m T p t.rounds t.k ∧
      t'.rounds = t.rounds ∧ t'.k = hiddenEnd S.m t.k := by
  intro v
  have h3 := hH.1.2.2.2.2.2.1
  have htP := hH.2.2.2.2.2.2.2.2.2.2.2.2.2
  obtain ⟨hcap, hzy, hzr, hind, out, st, st', tr, hL, hfin⟩ :=
    hidden_run_forward hh salted hpw S.m low high sch tPad hH T cap p basisAtD zl htp hwf h
  obtain ⟨hsz, -, hlhs, hood', hqn', hcn', hcbn', hrec⟩ := finalProgZ_left hfin
  obtain ⟨-, htr, -⟩ := FlockSoundness.Discharge.ZkExec.finalProgZ_facts hfin
  obtain ⟨hv1, hv2⟩ := checkHidden_deployed (ms := ms) (word := word) (leaf := leaf) S zl.rep cap b p zl.msgs t.rounds
    t.k h3
  obtain ⟨rest, hsam⟩ := samples_extend S.m word p t.rounds (t.k + 2) (List.range' 1 (levelsAt S.m - 2))
    ((hiddenLevel0T S.m word p zl.msgs t.rounds t.k zl.rep).1, [cap.toList, (foldAt S.m p 0).cap],
      [(hiddenLevel0T S.m word p zl.msgs t.rounds t.k zl.rep).2])
  generalize (List.range' 1 (levelsAt S.m - 2)).foldl (stepT S.m word p t.rounds (t.k + 2))
    ((hiddenLevel0T S.m word p zl.msgs t.rounds t.k zl.rep).1, [cap.toList, (foldAt S.m p 0).cap],
      [(hiddenLevel0T S.m word p zl.msgs t.rounds t.k zl.rep).2]) = A at hL hv1 hv2 hsam
  obtain ⟨hs, hoods, hconss, hlev, hext, hcaps, hpos, hzero, hpaths, hbound, hmsg, hyr, hood, hcbn, hqn, hcn, hrr,
    hkk⟩ := hL
  refine ⟨⟨hcap, hmsg, hood ▸ hood'.symm, hcbn ▸ hcbn'.symm, hqn ▸ hqn'.symm, hcn ▸ hcn'.symm, hzero.1.1,
    hzero.1.2.1, hzero.1.2.2, fun l hl h1 => (hpaths l hl h1).1, by rw [hzy, htP]⟩, ?_, ?_, ?_, htr ▸ hrr,
    htr ▸ hkk⟩
  · rw [hv1]
    rw [hlev, hext] at hsz hlhs
    exact last_holds_of p basisAtD (S.m - 7) (lastCols S.m) _ hbasis (by omega) _ _ st hs hoods hconss
      (fun cs hc => by
        have := hbound (consCtx cs) (by rw [hconss]; simp only [List.mem_map]; exact ⟨cs, hc, rfl⟩)
        simpa [consCtx] using this) hsz hlhs
  · rw [hv2]
    have hq0' : (hiddenLevel0 S.m).queries = hiddenQueries S.m := by
      rw [hiddenLevel0, hiddenSchedule_getD S.m 0 (by omega)]; rfl
    have hfl1 : 1 ≤ firstLanes S.m := by unfold firstLanes; split_ifs <;> omega
    refine ⟨hzr, by simp [msgsFrom, widesFrom]; omega, by rw [hzy, htP, Level.tPad, hq0'], hind, hyr, ?_⟩
    unfold opened
    rw [List.all_eq_true]
    intro e he
    rw [List.mem_iff_getElem] at he
    obtain ⟨j, hj, rfl⟩ := he
    have hL : (hiddenSchedule S.m).length = levelsAt S.m := hiddenSchedule_length S.m
    have hjL : j < levelsAt S.m := by
      simp only [List.length_zipIdx, List.length_zip, hL, hcaps, hpos, List.length_map, List.length_range,
        List.length_cons, List.length_range'] at hj
      omega
    simp only [List.getElem_zipIdx, List.getElem_zip, Nat.zero_add]
    have ec : (A.2.1)[j]'(by rw [hcaps]; simpa using hjL) = (capOf cap p j).toList := by
      simp only [hcaps, List.getElem_map, List.getElem_range]
    rw [ec, ← List.getD_eq_getElem _ noLevel, ← List.getD_eq_getElem _ [],
      hiddenSchedule_getD S.m j hjL, hpos]
    rcases j with _ | j
    · simp only [↓reduceIte, List.getD_cons_zero, capOf]
      have := hzero.2
      rw [hiddenLevel0, hiddenSchedule_getD S.m 0 (by omega), ite_eq_left rfl] at this
      have hgd : ∀ (o : List (Queried ByteArray)) d, o.getD 0 d = o.headD d := fun o d => by cases o <;> rfl
      rwa [hgd]
    · rw [ite_eq_right (by omega), ite_eq_right (by omega), Nat.add_zero, List.getD_cons_succ, hiddenOpenings,
        modifyHead_getD _ _ _ (by omega), List.getD_eq_getElem _ _ (by simp; omega)]
      simp only [List.getElem_map, List.getElem_range']
      have := (hpaths (j + 1) hjL (by omega)).2
      rw [PathsAt, paths] at this
      convert this using 3
      omega
  · rw [hrec, hoods, hsam]
    simp only [hiddenLevel0T_eq, hiddenStartT]
    rfl

end run

end Constructions.FlockTyped.Deployed
