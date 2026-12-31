module

public import Proofs.Constructions.FlockTyped.DeployedHiddenConverseStart

/-! **Masked Flock's opening against the deployed verifier, converse** (`hidden_runs`): where the typed masked check
holds and returns true on coins of the deployed counts and a proof of the masked shape, the deployed
`Flock.Zk.ligerito` runs to `hiddenEnd` and returns `hiddenRec`, and its lane phase's constraints are the check's
hand-over rows. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed.Converse
open Constructions.FlockTyped Constructions.FlockTyped.Deployed
open _root_.Flock (F128 F256 LigeritoProof Round LState Transcript Poly MerkleScheme)
open _root_.Flock.RecAlgebra (RunsT RunsL)
open FlockSoundness.Refine (lforIn_range_eq)

/-- The typed masked level 0 has level 1's dimensions, on coins of the deployed counts. -/
theorem hiddenLevel0T_dims (m : ℕ) (p : LigeritoProof) (z : _root_.Flock.Zk.Level0Msgs) (C : Array (Array F128))
    (k rep : ℕ) (hans : HiddenAnswered m C k) (hcc : (hiddenLevel0 m).cols = (levelAt m 0).cols)
    (hq0 : (hiddenLevel0 m).queries = hiddenQueries m) :
    Dims m 1 (hiddenLevel0T m word p z (roundsOf C) k rep).1 ∧
      (hiddenLevel0T m word p z (roundsOf C) k rep).1.levels = [] := by
  rw [hiddenLevel0T_eq]
  refine ⟨⟨rfl, by simp, ?_, ?_⟩, rfl⟩
  · intro o ho
    simp only [hiddenStartT, List.cons_append, List.nil_append, List.mem_cons, List.not_mem_nil, or_false] at ho
    rcases ho with rfl | rfl | rfl
    · exact .inl ⟨rfl, by simp [coinsAt_roundsOf, hans.point]⟩
    · exact .inr ⟨0, by omega, rfl, by simp [coinsAt_roundsOf, hans.samples.1, Nat.add_comm]⟩
    · exact .inr ⟨0, by omega, rfl, by simp [coinsAt_roundsOf, hans.samples.2.2.1, Nat.add_comm]⟩
  · intro cs hcs
    simp only [List.mem_singleton] at hcs
    subst hcs
    dsimp only
    refine ⟨by omega, hcc, batching_fit _ _ _ _ ?_⟩
    have := hans.queries.2.1
    simpa [coinsAt_roundsOf, hq0, Nat.add_comm] using this

theorem hiddenLevel0T_pos (m : ℕ) (p : LigeritoProof) (z : _root_.Flock.Zk.Level0Msgs) (rs : Array Round)
    (k rep : ℕ) : (hiddenLevel0T m word p z rs k rep).2 =
      positions (fun c : F128 => c.lo.toNat) (hiddenLevel0 m) (coinsAt rs (k + 8 + firstLanes m)).toList := by
  rw [hiddenLevel0T_eq]

/-- A described run of the state program `y`, each of whose ends runs `g` as wanted, is a run of `y.run st >>= g`. -/
theorem RunsT.of_exL {β γ : Type} {C : Array (Array F128)} {y : _root_.Flock.LM β}
    {g : β × LState → _root_.Flock.Transcript.TM γ} {st : LState} {k K : ℕ} {B : γ}
    {Q : β → LState → ℕ → Prop}
    (h : ∃ b st' k', RunsL C y st k k' b st' ∧ Q b st' k')
    (hg : ∀ b st' k', Q b st' k' → RunsT C (g (b, st')) k' K B) :
    RunsT C (StateT.run y st >>= g) k K B := by
  obtain ⟨b, st', k', h, hq⟩ := h
  exact _root_.Flock.RecAlgebra.RunsT.bind (a := (b, st')) h (hg b st' k' hq)

section run
variable {ms : MerkleScheme} {leaf : List Word → List Bool → ByteArray} {C : Array (Array F128)}

/-- Level 0's deployed Merkle check, from the masked check's paths at level 0 on coins of the deployed counts. -/
theorem hidden_merkle0 (hh : Hashes ms word leaf) (salted : ms.saltBytes ≠ 0) (S : Constraints)
    (sch : _root_.Flock.Schedule)
    (tPad : ℕ) (hH : HiddenMatches S.m sch tPad) (cap : Array ByteArray) (p : LigeritoProof)
    (z : _root_.Flock.Zk.Level0Msgs) (r k : ℕ) (hans : HiddenAnswered S.m C k) (hshape : HiddenShape S.m cap p z)
    (hp0 : pathsAt ms.node leaf (8 * ms.saltBytes) (2 ^ (hiddenLevel0 S.m).lanes + extraLanes) (hiddenLevel0 S.m)
      cap.toList (hiddenLevel0T S.m word p z (roundsOf C) k r).2
      ((hiddenOpenings S.m word p).headD ⟨[], [], []⟩) = true) :
    _root_.Flock.merkleCheck ms cap (sch.levels.getD 0 default).cap (sch.levels.getD 0 default).d
      (_root_.Flock.positions (sch.levels.getD 0 default) C[k + 8 + firstLanes S.m]!) p.initialProof.rows
      p.initialProof.siblings p.initialProof.salts
      (2 ^ (sch.levels.getD 0 default).lanes + _root_.Flock.Zk.EXTRA_LANES) =
      .ok () := by
  have h3 := hH.1.2.2.2.2.2.1
  obtain ⟨-, hseam0, hq0, -, hla0, hd0, hc0, hs0, -⟩ := hH
  have hq0' : (hiddenLevel0 S.m).queries = hiddenQueries S.m := by
    rw [hiddenLevel0, hiddenSchedule_getD S.m 0 (by omega)]; rfl
  rw [hiddenLevel0T_pos, coinsAt_roundsOf] at hp0
  exact merkle0_of_paths hh salted S.m cap p (sch.levels.getD 0 default) hseam0 hq0 hla0 hd0 hc0 hs0 hq0'
    (by omega) C[k + 8 + firstLanes S.m]! (by rw [hans.queries.1, hq0, hq0'])
    ⟨hshape.2.2.2.2.2.2.1, hshape.2.2.2.2.2.2.2.1, hshape.2.2.2.2.2.2.2.2.1⟩ hp0

open FlockSoundness.Discharge.ZkExec (finalProgZ kOf) in
/-- The masked final check after the level loop: it runs on the loop's end state, returning `hiddenRec`. -/
theorem hidden_fin (S : Constraints) (high : S.m ≤ 35) (sch : _root_.Flock.Schedule) (hM : MatchesAbove S.m sch)
    (hk0 : sch.k0 = firstLanes S.m) (p : LigeritoProof) (basisAtD : Array F256 → ℕ → Array F256)
    (T : F128) (b : Batched F128 (Affine F128 (padCount S)) S) (k : ℕ) (hans : HiddenAnswered S.m C k)
    (hwidth : (basisAtD (FlockSoundness.Refine.origE (wides (widesFrom (roundsOf C) (k + 2) (firstLanes S.m)))
      (levelArrays (lanesAfter S.m (roundsOf C) (k + 2)))) (lastCols S.m)).size = 2 ^ lastCols S.m)
    (hbasis : ∀ y < 2 ^ lastCols S.m, (basisAtD (FlockSoundness.Refine.origE
      (wides (widesFrom (roundsOf C) (k + 2) (firstLanes S.m))) (levelArrays (lanesAfter S.m (roundsOf C) (k + 2))))
      (lastCols S.m))[y]! = wide (Constructions.FlockTyped.basisAt (S.m - 7)
        (fun y => if h : y < 2 ^ (S.m - 7) then b.basis[y] else 0)
        (origT (widesFrom (roundsOf C) (k + 2) (firstLanes S.m)) (lanesAfter S.m (roundsOf C) (k + 2)) ++
          bitsT (lastCols S.m) y)))
    (a : Carried F128 F128 × List (List ByteArray) × List (List ℕ)) (hd1 : Dims S.m 1 a.1) (hd2 : a.1.levels = [])
    (L D : Carried F128 F128 × List ℕ)
    (hL : L = lastOf packing.pack word S.m p (roundsOf C) (k + 2)
      (typedFrom packing.pack word S.m p (roundsOf C) (k + 2) a (levelsAt S.m - 1)).1)
    (hD : D = Deployed.lastT S.m word p (roundsOf C) (k + 2)
      ((List.range' 1 (levelsAt S.m - 2)).foldl (Deployed.stepT S.m word p (roundsOf C) (k + 2)) a).1)
    (hhold : Hold (lastEquation (lastCols S.m) (residual omega (S.m - 7) (lastCols S.m)
        (fun y => if h : y < 2 ^ (S.m - 7) then b.basis[y] else 0) (widesFrom (roundsOf C) (k + 2) (firstLanes S.m))
        D.1.levels D.1.samples D.1.cons) p.finalProof.yr.toList D.1.claim.1))
    (v : ℕ × Array ByteArray × Array (Array F256) × ℕ) (st : LState) (kk : ℕ)
    (hk : kk = startAt S.m (k + 2) (levelsAt S.m - 1) + 7)
    (hs : st.s = wide L.1.claim.1) (hoo : st.oods = (L.1.samples.map oodCtx).toArray)
    (hco : st.conss = (L.1.cons.map consCtx).toArray)
    (hood : st.ood = p.oodValues.size) (hqn : st.qn = p.queryNonces.size) (hcn : st.cn = p.consistencyNonces.size)
    (hcbn : st.cbn = p.claimNonces.size)
    (hlev : v.2.2.1 = levelArrays L.1.levels)
    (hext' : v.2.2.2 = lastCols S.m)
    (hsam : ∃ o rest, a.1.samples = o :: rest ∧ o.β = oneAt (roundsOf C) (k + 1)) :
    ∃ b' st' k', RunsL C (finalProgZ p basisAtD sch.n T
        (#[] ++ ((widesFrom (roundsOf C) (k + 1 + 1) sch.k0).map wide).toArray)
        (kOf C[k + 1 + 1 + sch.k0]!, kOf C[k + 1 + 1 + sch.k0 + 1]!) v.2.2.1 v.2.2.2) st kk k' b' st' ∧
      (k' = hiddenEnd S.m k ∧ b' = hiddenRec S.m T p (roundsOf C) k) := by
  have h3 := hM.2.2.2.2.2.1
  have hLv := lastOf_levels packing.pack word S.m p (roundsOf C) (k + 2) a hd2 (by omega)
  have hLD : L = D := by
    rw [hL, hD]; unfold typedFrom; rw [show levelsAt S.m - 1 - 1 = levelsAt S.m - 2 by omega]; rfl
  rw [← hLD] at hhold
  have hb0 : (((L.1.samples.map oodCtx).toArray)[0]!).beta = oneAt (roundsOf C) (k + 1) := by
    obtain ⟨o, rest, ha, ho⟩ := hsam
    obtain ⟨rest', hX⟩ := samples_extend S.m word p (roundsOf C) (k + 2) (List.range' 1 (levelsAt S.m - 2)) a
    rw [hLD, hD, hX, ha]
    simpa [oodCtx] using ho
  subst hL
  have hinit : (#[] ++ ((widesFrom (roundsOf C) (k + 1 + 1) sch.k0).map wide).toArray) =
      wides (widesFrom (roundsOf C) (k + 2) (firstLanes S.m)) := by simp [wides, hk0]
  refine ⟨⟨T, #[((st.oods[0]!).beta, p.oodValues[0]!)],
    #[] ++ ((widesFrom (roundsOf C) (k + 1 + 1) sch.k0).map wide).toArray,
    (kOf C[k + 1 + 1 + sch.k0]!, kOf C[k + 1 + 1 + sch.k0 + 1]!)⟩, st, kk,
    ⟨le_rfl, fun P => ⟨P, fun _ => ByteArray.empty, fun rs _ => ?_⟩⟩, hk.trans rfl, ?_⟩
  · have hF := final_runsZ S high sch hM p basisAtD _ C (k + 2) hans.above a hd1 hd2
      (by simp [widesFrom]) hwidth hbasis hhold st hs hoo hco ⟨hood, hqn, hcn, hcbn⟩ T
      (kOf C[k + 1 + 1 + sch.k0]!, kOf C[k + 1 + 1 + sch.k0 + 1]!) ⟨rs, kk, P⟩
    rw [← hinit, ← hLv, ← hlev, ← hext'] at hF
    exact hF
  · rw [hoo, hb0, hiddenRec, hinit, hk0]
    simp only [wides, hiddenCoins, wideAt, coinsAt_roundsOf, kOf, wide, show k + 1 + 1 = k + 2 by omega,
      show k + 2 + firstLanes S.m + 1 = k + 3 + firstLanes S.m by omega]

/-- **The deployed masked opening runs where the typed masked check accepts**: on coins of the deployed counts from
round k (`HiddenAnswered`), a proof of the masked shape (`HiddenShape`), level 0's padding at the masked schedule's
length and repetition one of two, a deployed basis that is the typed one at the original point (`hwidth`, `hbasis`),
and the typed `checkHidden` holding its last equation and returning true, the deployed `Flock.Zk.ligerito` runs from
round k to `hiddenEnd` on every record whose rounds are the coins, returning `hiddenRec`. -/
theorem hidden_runs_of (hh : Hashes ms word leaf) (salted : ms.saltBytes ≠ 0) (S : Constraints) (low : 25 ≤ S.m)
    (high : S.m ≤ 35) (sch : _root_.Flock.Schedule) (tPad : ℕ) (hH : HiddenMatches S.m sch tPad)
    (cap : Array ByteArray) (p : LigeritoProof) (z : _root_.Flock.Zk.Level0Msgs) (r : ℕ) (hr : r < 2)
    (basisAtD : Array F256 → ℕ → Array F256) (T : F128) (b : Batched F128 (Affine F128 (padCount S)) S)
    (k : ℕ) (hans : HiddenAnswered S.m C k) (hshape : HiddenShape S.m cap p z)
    (hwidth : (basisAtD (FlockSoundness.Refine.origE (wides (widesFrom (roundsOf C) (k + 2) (firstLanes S.m)))
      (levelArrays (lanesAfter S.m (roundsOf C) (k + 2)))) (lastCols S.m)).size = 2 ^ lastCols S.m)
    (hbasis : ∀ y < 2 ^ lastCols S.m, (basisAtD (FlockSoundness.Refine.origE
      (wides (widesFrom (roundsOf C) (k + 2) (firstLanes S.m))) (levelArrays (lanesAfter S.m (roundsOf C) (k + 2))))
      (lastCols S.m))[y]! = wide (Constructions.FlockTyped.basisAt (S.m - 7)
        (fun y => if h : y < 2 ^ (S.m - 7) then b.basis[y] else 0)
        (origT (widesFrom (roundsOf C) (k + 2) (firstLanes S.m)) (lanesAfter S.m (roundsOf C) (k + 2)) ++
          bitsT (lastCols S.m) y)))
    (hhold : Hold (checkHidden omega packing.pack (fun c : F128 => c.lo.toNat) _root_.Flock.Zk.PAD_C ms.node leaf
      (8 * ms.saltBytes) S r cap.toList b
      ((hiddenResponse S.m p z).over (S := S) (fun s x => Affine.received x s.index) Affine.clear)
      (hiddenCoins S.m (roundsOf C) k) (hiddenOpenings S.m word p)).2.1)
    (hbit : (checkHidden omega packing.pack (fun c : F128 => c.lo.toNat) _root_.Flock.Zk.PAD_C ms.node leaf
      (8 * ms.saltBytes) S r cap.toList b
      ((hiddenResponse S.m p z).over (S := S) (fun s x => Affine.received x s.index) Affine.clear)
      (hiddenCoins S.m (roundsOf C) k) (hiddenOpenings S.m word p)).2.2 = true) :
    RunsT C (_root_.Flock.Zk.ligerito ms sch T cap p basisAtD ⟨tPad, r, z⟩) k (hiddenEnd S.m k)
      (hiddenRec S.m T p (roundsOf C) k) := by
  have h3 := hH.1.2.2.2.2.2.1
  obtain ⟨hM, hseam0, hq0, hcols0, hla0, hd0, hc0, hs0, hq2, hfl, hcc, h13, h4c, htP⟩ := hH
  have hM' := hM
  obtain ⟨hn, hk0, hext, hsize, ⟨hn7, h2, hl0, hc0', hl4, hcols, hext'⟩, -, hlv⟩ := hM
  obtain ⟨hcap, hmsz, hosz, hcsz, hqsz, hnsz, hcapw, hsibw, hsibs, hwid, hybar⟩ := hshape
  have hq0' : (hiddenLevel0 S.m).queries = hiddenQueries S.m := by
    rw [hiddenLevel0, hiddenSchedule_getD S.m 0 (by omega)]; rfl
  have hfl1 : 1 ≤ firstLanes S.m := by unfold firstLanes; split_ifs <;> omega
  have hfl6 : firstLanes S.m ≤ 6 := by unfold firstLanes; split_ifs <;> omega
  obtain ⟨hv1, hv2⟩ := checkHidden_deployed (ms := ms) (word := word) (leaf := leaf) S r cap b p z (roundsOf C) k h3
  rw [hv2] at hbit
  obtain ⟨-, -, -, hind, hyr, hop⟩ := hbit
  obtain ⟨hp0, hpaths⟩ := opened_paths ms.node leaf (8 * ms.saltBytes) S.m cap p (roundsOf C) (k + 2)
    (hiddenLevel0T S.m word p z (roundsOf C) k r) h3 hop
  rw [hv1] at hhold
  have hmc0 := hidden_merkle0 hh salted S sch tPad ⟨hM', hseam0, hq0, hcols0, hla0, hd0, hc0, hs0, hq2, hfl, hcc, h13,
    h4c, htP⟩ cap p z r k hans ⟨hcap, hmsz, hosz, hcsz, hqsz, hnsz, hcapw, hsibw, hsibs, hwid, hybar⟩ hp0
  clear hp0 hop hv1 hv2
  unfold _root_.Flock.Zk.ligerito
  refine RunsT.bind (RunsT.check hcap) ?_
  refine RunsT.bind (RunsT.check (by simp [hybar, htP, _root_.Flock.Zk.EXTRA_LANES, hr])) ?_
  refine RunsT.bind (RunsT.label _) ?_
  refine RunsT.bind (RunsT.absorbF _) ?_
  refine RunsT.bind (RunsT.absorbBytes _) ?_
  refine RunsT.bind (RunsT.label _) ?_
  refine RunsT.of_exL (Q := fun b _ k' => k' = hiddenEnd S.m k ∧ b = hiddenRec S.m T p (roundsOf C) k) ?_
    (fun b st' k' ⟨hk', hb⟩ => by subst hk' hb; exact _root_.Flock.RecAlgebra.RunsT.pure _)
  have hind' : _root_.Flock.Zk.rhoIndependent (FlockSoundness.Discharge.ZkExec.kOf C[k + 1 + 1 + sch.k0]!,
      FlockSoundness.Discharge.ZkExec.kOf C[k + 1 + 1 + sch.k0 + 1]!) = true := by
    unfold _root_.Flock.Zk.rhoIndependent
    refine isZero_iff.mpr ?_
    have := hind
    simp only [independent, hiddenCoins, wideAt, coinsAt_roundsOf, Bool.not_eq_eq_eq_not, Bool.not_true,
      decide_eq_false_iff_not] at this
    rw [hk0, show k + 1 + 1 + firstLanes S.m = k + 2 + firstLanes S.m by omega,
      show k + 2 + firstLanes S.m + 1 = k + 3 + firstLanes S.m by omega]
    exact this
  refine RunsL.ex_bind (RunsL.lift (RunsT.sampleVec (by omega) (by rw [hans.point, hn]))) ?_
  refine RunsL.ex_bind (_root_.Flock.RecAlgebra.nextOod_runs (Array.getElem?_eq_getElem (by dsimp only; omega))) ?_
  refine RunsL.ex_bind (RunsL.lift (RunsT.absorbF _)) ?_
  refine RunsL.ex_bind (_root_.Flock.RecAlgebra.claimPow_runs (by dsimp only; omega)) ?_
  refine RunsL.ex_bind (RunsL.lift (RunsT.sample hans.batch)) ?_
  refine RunsL.ex_bind (RunsL.modify' _) ?_
  refine RunsL.ex_bind (_root_.Flock.RecAlgebra.nextMsg_runs (Array.getElem?_eq_getElem (by dsimp only; omega))) ?_
  refine RunsL.ex_bind (RunsL.modify' _) ?_
  dsimp only
  rw [lforIn_range_eq sch.k0]
  refine RunsL.ex_bind (lanesZ_runs p sch ⟨tPad, r, z⟩ sch.k0 0 (#[], 0, 0) _ (k + 1 + 1) (by omega) (by omega)
    (fun i hi => by have := hans.lanes i (by omega); rwa [show k + 1 + 1 + i = k + 2 + i by omega])
    (by dsimp only; rw [hmsz, msgAt, ite_eq_right (by omega), hk0]; omega) hind') ?_
  have hmR : msgAt S.m (levelsAt S.m - 1) = firstLanes S.m + 4 + 7 * (levelsAt S.m - 1 - 1) := by
    simp only [msgAt]; rw [ite_eq_right (by omega)]
  have hcl0 : sch.n - sch.k0 = (levelAt S.m 0).cols := by rw [hn, hk0]; rfl
  refine RunsL.ex_bind (RunsL.lift (RunsT.absorbBytes _)) ?_
  refine RunsL.ex_bind (_root_.Flock.RecAlgebra.oodIntro_runs (by omega)
    (by rw [show k + 1 + 1 + sch.k0 + 2 = k + 4 + firstLanes S.m by omega, hans.samples.1, hcl0])
    (by rw [show k + 1 + 1 + sch.k0 + 2 + 1 = k + 5 + firstLanes S.m by omega]; exact hans.samples.2.1)
    (Array.getElem?_eq_getElem (by dsimp only; omega)) (Array.getElem?_eq_getElem (by dsimp only; omega))
    (by dsimp only; omega)) ?_
  refine RunsL.ex_bind_at (k + 8 + firstLanes S.m) (_root_.Flock.RecAlgebra.oodIntro_runs (by omega)
    (by rw [show k + 1 + 1 + sch.k0 + 2 + 1 + 1 = k + 6 + firstLanes S.m by omega, hans.samples.2.2.1, hcl0])
    (by rw [show k + 1 + 1 + sch.k0 + 2 + 1 + 1 + 1 = k + 7 + firstLanes S.m by omega]; exact hans.samples.2.2.2)
    (Array.getElem?_eq_getElem (by dsimp only; omega)) (Array.getElem?_eq_getElem (by dsimp only; omega))
    (by dsimp only; omega)) (by omega) ?_
  refine RunsL.ex_bind (queryLevel0_runs hseam0.q_ne_zero (by rw [hans.queries.1, hq0, hq0'])
    (by rw [show k + 8 + firstLanes S.m + 1 = k + 9 + firstLanes S.m by omega, hans.queries.2.1, hq0, hq0'])
    (by dsimp only; omega) (by dsimp only; omega) hmc0) ?_
  dsimp only
  rw [lforIn_range_eq, List.forIn_pure_yield_eq_foldl]
  refine RunsL.ex_bind (_root_.Flock.RecAlgebra.RunsL.pure _) ?_
  refine RunsL.ex_bind (_root_.Flock.RecAlgebra.nextMsg_runs (Array.getElem?_eq_getElem (by dsimp only; omega))) ?_
  refine RunsL.ex_bind (_root_.Flock.RecAlgebra.claimPow_runs (by dsimp only; omega)) ?_
  refine RunsL.ex_bind (RunsL.lift (RunsT.sample (by
    rw [show k + 8 + firstLanes S.m + 1 + 1 = k + 10 + firstLanes S.m by omega]; exact hans.queries.2.2))) ?_
  refine RunsL.ex_bind (RunsL.modify' _) ?_
  refine RunsL.ex_seq (loop_of_typed hh salted packing.pack pack_word S sch hM' cap p C (k + 2) hans.above hyr hmsz hosz
    hcsz hqsz hnsz (fun l hl h1 => hwid l hl h1) (fun l hl h1 => hpaths l hl h1)
    ((hiddenLevel0T S.m word p z (roundsOf C) k r).1, [cap.toList, (foldAt S.m p 0).cap],
      [(hiddenLevel0T S.m word p z (roundsOf C) k r).2]) _ _ _ ?inv0) ?fin
  case inv0 =>
    clear hhold hpaths hwidth hbasis
    refine hidden_sim0 pack_word S.m low high sch tPad ⟨hM', hseam0, hq0, hcols0, hla0, hd0, hc0, hs0, hq2, hfl,
      hcc, h13, h4c, htP⟩ p z r hr k hans hybar hmc0 _ _ ?y1 ?y2 _ _ _ ?mA ?mB ?mq _ _ rfl rfl rfl rfl rfl rfl rfl
      rfl rfl rfl
    all_goals exact getElem!_pos _ _ _
  case fin =>
    rintro v st kk ⟨hk, ⟨hs, hoo, hco⟩, hood, hqn, hcn, hcbn, hlev, hext'⟩
    have hdims := hiddenLevel0T_dims S.m p z C k r hans hcc hq0'
    refine hidden_fin S high sch hM' hk0 p basisAtD T b k hans hwidth hbasis
      ((hiddenLevel0T S.m word p z (roundsOf C) k r).1, [cap.toList, (foldAt S.m p 0).cap],
        [(hiddenLevel0T S.m word p z (roundsOf C) k r).2]) hdims.1 hdims.2 _ _ rfl rfl hhold
      v st kk hk hs hoo hco hood hqn hcn hcbn hlev hext' ?_
    rw [hiddenLevel0T_eq]
    exact ⟨_, _, rfl, rfl⟩

end run

end Constructions.FlockTyped.Deployed.Converse
