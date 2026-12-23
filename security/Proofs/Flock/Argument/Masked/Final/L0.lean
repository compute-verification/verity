import Proofs.Flock.Argument.Masked.Final

/-!
# The final return's level 0 at our table

`q0Zk_opened`: the level-0 positions Core's coins query are among the model's opened positions (the deployed
`q0At_opened`).
-/

set_option autoImplicit false

namespace FlockArgument.Masked

open Verity Verity.Flock Verity.Flock.Argument FlockArgument FlockDeploy
open FlockSoundness FlockSoundness.Discharge FlockSoundness.Discharge.Composed FlockSoundness.Discharge.ZkEveryCoin
open FlockSoundness.Refine FlockSoundness.Model FlockSoundness.Discharge.ZkSession
open Rounds (Message History)

set_option synthInstance.maxSize 100000
set_option synthInstance.maxHeartbeats 1000000 -- instance search over the view's and the randomness's product types

variable {s : Setting} {t : _root_.Flock.Stmt}

/-- `t`'s `--zk` level 0 is a `ZkTab`'s. -/
theorem lv0Zk_eq (z : ZkHidden.ZkTab t) : lv0Zk t = lv0Z z := by
  unfold lv0Zk
  rw [z.hz]

/-- **Repetition `r`'s level-0 query positions at Core's coins are opened positions** (the deployed `q0At_opened`):
each is below `2^d` (`positions_lt_d`), queried by the model's coins (`q0s`, below `2^logLen`), of which there are
`2·q = t_pad`, so `padPos` opens it, at the tree position of some opened position (`coinedOf_s0_val`). -/
theorem q0Zk_opened (z : ZkHidden.ZkTab t) (c : Message × Live s) (r : Fin 2) {p : ℕ}
    (hp : p ∈ q0Zk s t c.2 r.val) :
    p < 2 ^ (lv0Z z).d ∧
      ∃ a : Fin (tabZk z.table t).z.nS, (((tabZk z.table t).T (czZk s t z.table c)).s0 (.inl a)).val = p := by
  obtain ⟨-, -, -, -, ht2, hdim, hlv, -, -⟩ := FlockSoundness.Discharge.ZkExec.zk_schedule_seams _ _ _ _ z.hz
  obtain ⟨-, hL2, -, -, -, -, -⟩ := hdim
  obtain ⟨hd, -, -, -, -, -⟩ := Claims.ZKMal.Masked.zkLevel0 z.hz
  obtain ⟨hrate, -⟩ := FlockSoundness.Discharge.ZkExec.zk_schedule_pad _ _ _ z.hz
  have hd' : (lv0Z z).d = (lv0Z z).cols + (lv0Z z).rate := hd
  have hrate' : (lv0Z z).rate = 1 := hrate
  obtain ⟨hts, hLs, hcs⟩ := tabSizesZ z
  have hseam : FlockSoundness.Refine.LevelSeam (lv0Z z) := hlv 0 (by omega)
  have hq : q0Zk s t c.2 r.val = _root_.Flock.positions (lv0Z z)
      ((Array.range (lv0Z z).q).map fun e => ligCoin s t c.2 r.val (fun sch => sch.k0 + 8) e) := by
    unfold q0Zk
    rw [lv0Zk_eq z]
  rw [hq] at hp
  have hlt : p < 2 ^ (lv0Z z).d := FlockComplete.Replay.Lg.positions_lt_d hseam _ p hp
  refine ⟨hlt, ?_⟩
  have hd1 : (lv0Z z).d = z.table.sch.level₀.logCols + 1 := by
    rw [hcs]
    omega
  obtain ⟨e, he, hep⟩ := Array.mem_iff_getElem.1 hp
  have hsz : (_root_.Flock.positions (lv0Z z)
      ((Array.range (lv0Z z).q).map fun e => ligCoin s t c.2 r.val (fun sch => sch.k0 + 8) e)).size = (lv0Z z).q :=
    FlockSoundness.Refine.positions_size _ hseam _
  have he2 : e < z.table.t / 2 := by
    show e < z.tPad / 2
    have ht2' : z.tPad = 2 * (lv0Z z).q := ht2
    rw [ht2']
    omega
  have hmem : p ∈ (Composed.bodyOf z.table t).queries (czZk s t z.table c).rest := by
    show p ∈ (List.ofFn ((czZk s t z.table c).rest.q0s 0) ++ List.ofFn ((czZk s t z.table c).rest.q0s 1)).map Fin.val
    have hv : ((czZk s t z.table c).rest.q0s r ⟨e, he2⟩).val = p := by
      show (q0Zk s t c.2 r.val)[e]! % 2 ^ z.table.sch.level₀.logLen = p
      rw [hq, getElem!_pos _ e he, hep,
        Nat.mod_eq_of_lt (lt_of_lt_of_le hlt (Nat.pow_le_pow_right (by norm_num) (by omega)))]
    refine List.mem_map.2 ⟨_, ?_, hv⟩
    fin_cases r
    · exact List.mem_append_left _ (List.mem_ofFn.2 ⟨_, rfl⟩)
    · exact List.mem_append_right _ (List.mem_ofFn.2 ⟨_, rfl⟩)
  have hlen : ((Composed.bodyOf z.table t).queries (czZk s t z.table c).rest).length ≤ z.table.t := by
    show ((List.ofFn ((czZk s t z.table c).rest.q0s 0) ++ List.ofFn ((czZk s t z.table c).rest.q0s 1)).map
      Fin.val).length ≤ _
    simp only [List.length_map, List.length_append, List.length_ofFn]
    omega
  obtain ⟨a, ha⟩ := Claims.ZKMal.Masked.FinRep.padPos_mem hlen hmem
    (show p < 2 ^ (z.table.sch.level₀.logCols + 1) by rw [← hd1]; exact hlt)
  exact ⟨a, (Composed.coinedOf_s0_val Claims.ZKMal.Masked.PE _ _ _ hts hLs (.inl a)).trans ha⟩

/-! ## The source's level-0 rows and salts at an opened position -/

/-- `at0C` at an opened position's tree position is its value there (the deployed `at0_s0`). -/
theorem at0C_s0 (z : ZkHidden.ZkTab t) (cz : CoinsZK (tabZk z.table t).Rest) {α : Type} (d : α)
    (f : Fin (tabZk z.table t).z.nS → α) (a : Fin (tabZk z.table t).z.nS) :
    at0C z.table t cz d f (((tabZk z.table t).T cz).s0 (.inl a)).val = f a := by
  unfold at0C
  simp only [Fin.isLt, ↓reduceDIte, Fin.eta, Equiv.symm_apply_apply]

/-- **The source's level-0 row and salt at an opened position are the honest prover's** (the deployed `srcV_open0`, at
one table): where the model admits Core's coins its output is the view, whose row at the tree position of opened
position `a` is `encodeRowsZk`'s row there (`row0Z`) and whose salt is `maskTape cell`'s level-0 salt fitted to 192
bytes (`salt0_readZ`). -/
theorem srcZk_open0_of (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) (hA : (tabZk z.table t).Admits (czZk s t z.table c))
    (a : Fin (tabZk z.table t).z.nS) :
    (srcZk s t z c w cell 0).row0 (((tabZk z.table t).T (czZk s t z.table c)).s0 (.inl a)).val =
        (FlockComplete.encodeRowsZk (lv0Z z) z.tPad (FlockComplete.packed (trZ t w cell) (stZ t).m)
          ((maskTape cell).extra 0) ((maskTape cell).lanePad 0))[(((tabZk z.table t).T
            (czZk s t z.table c)).s0 (.inl a)).val]! ∧
      (srcZk s t z c w cell 0).salt0 (((tabZk z.table t).T (czZk s t z.table c)).s0 (.inl a)).val =
        FlockComplete.fitBytes 192
          ((maskTape cell).salt 0 0 0 (((tabZk z.table t).T (czZk s t z.table c)).s0 (.inl a)).val) := by
  set T := (tabZk z.table t).T (czZk s t z.table c)
  have e : ZkView.row0 ((vZk s t z c w cell).rows a, (vZk s t z c w cell).xrows a) =
      ZkView.row0 (T.col0At (witZk z.table t w) (readZ z cell).1 (T.s0 (.inl a))) := by
    rw [vZk, cellRandZk_eq]
    unfold ZkView.Coined.col0At
    simp only [Equiv.symm_apply_apply]
    rfl
  have es : (vZk s t z c w cell).salts0 a = (readZ z cell).2.1 (.inl (T.s0 (.inl a))) := by
    rw [vZk, cellRandZk_eq]
    rfl
  rw [srcZk_view z c w cell hA]
  simp only [tabSrcViewC, ↓reduceIte]
  rw [at0C_s0, at0C_s0, e, row0Z, es, salt0_readZ]
  exact ⟨rfl, rfl⟩

/-! ## Level 0's openings at the queried positions -/

/-- **Level 0's commitment read from the source agrees with the honest one at the queried positions** (the deployed
`fill0_open0`, at one table): where the model admits Core's coins, a commitment whose rows and salts are the source's
by tree position and one whose rows are `encodeRowsZk`'s and whose salts are `maskTape cell`'s fitted to 192 bytes
(`commitPZk`'s at `hm96-sha512/v1`) have the same row and salt at each of repetition `r`'s level-0 query positions
(`q0Zk_opened`, `srcZk_open0_of`). -/
theorem fill0Z_open0_of (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) (hA : (tabZk z.table t).Admits (czZk s t z.table c)) (r : Fin 2)
    {cmC cmP : FlockComplete.Commit}
    (hC : cmC.rows = (Array.range (2 ^ (lv0Z z).d)).map (srcZk s t z c w cell 0).row0 ∧
      cmC.salts = (Array.range (2 ^ (lv0Z z).d)).map (srcZk s t z c w cell 0).salt0)
    (hP : cmP.rows = FlockComplete.encodeRowsZk (lv0Z z) z.tPad (FlockComplete.packed (trZ t w cell) (stZ t).m)
        ((maskTape cell).extra 0) ((maskTape cell).lanePad 0) ∧
      cmP.salts = (Array.range (2 ^ (lv0Z z).d)).map fun q => FlockComplete.fitBytes 192 ((maskTape cell).salt 0 0 0 q))
    {p : ℕ} (hp : p ∈ q0Zk s t c.2 r.val) : cmC.rows[p]! = cmP.rows[p]! ∧ cmC.salts[p]! = cmP.salts[p]! := by
  obtain ⟨hlt, a, ha⟩ := q0Zk_opened z c r hp
  obtain ⟨hrow, hsalt⟩ := srcZk_open0_of z c w cell hA a
  rw [ha] at hrow hsalt
  refine ⟨?_, ?_⟩
  · rw [hC.1, FlockSoundness.Refine.getElem!_range_map _ hlt, hrow, hP.1]
  · rw [hC.2, FlockSoundness.Refine.getElem!_range_map _ hlt, hsalt, hP.2, FlockSoundness.Refine.getElem!_range_map _ hlt]

/-- **Level 0 opened from the two commitments at repetition `r`'s query positions is the same** (`openP`'s rows and
salts, pointwise at `q0Zk`'s positions, `fill0Z_open0_of`). -/
theorem openP_l0Z_of (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) (hA : (tabZk z.table t).Admits (czZk s t z.table c)) (r : Fin 2)
    {cmC cmP : FlockComplete.Commit}
    (hC : cmC.rows = (Array.range (2 ^ (lv0Z z).d)).map (srcZk s t z c w cell 0).row0 ∧
      cmC.salts = (Array.range (2 ^ (lv0Z z).d)).map (srcZk s t z c w cell 0).salt0)
    (hP : cmP.rows = FlockComplete.encodeRowsZk (lv0Z z) z.tPad (FlockComplete.packed (trZ t w cell) (stZ t).m)
        ((maskTape cell).extra 0) ((maskTape cell).lanePad 0) ∧
      cmP.salts = (Array.range (2 ^ (lv0Z z).d)).map fun q => FlockComplete.fitBytes 192 ((maskTape cell).salt 0 0 0 q))
    (ms : _root_.Flock.MerkleScheme) :
    (FlockComplete.openP ms cmC (lv0Z z) (q0Zk s t c.2 r.val)).rows =
        (FlockComplete.openP ms cmP (lv0Z z) (q0Zk s t c.2 r.val)).rows ∧
      (FlockComplete.openP ms cmC (lv0Z z) (q0Zk s t c.2 r.val)).salts =
        (FlockComplete.openP ms cmP (lv0Z z) (q0Zk s t c.2 r.val)).salts := by
  have key := fun p (hp : p ∈ q0Zk s t c.2 r.val) => fill0Z_open0_of z c w cell hA r hC hP hp
  unfold FlockComplete.openP
  refine ⟨Array.map_congr_left fun p hp => (key p hp).1, ?_⟩
  dsimp only
  split_ifs
  · rfl
  · exact Array.map_congr_left fun p hp => (key p hp).2

/-! ## The two repetitions open level 0 at the same positions -/

/-- **A repetition's PIOP takes `piopRoundsZk` rounds** at the statement's extra claims: `piopZk` of the one table's
setup (`ZkTables.piopZk_ofCircuit`, `extras.size = points·regions`). -/
theorem piopZk_roundsZ (z : ZkHidden.ZkTab t) {ω : Live s} {extras : Array _root_.Flock.Claim}
    (he : (stZ t).extra (ptsLZ s ω) = .ok extras) :
    FlockComplete.piopZk (stZ t) extras = FlockComplete.piopRoundsZk s.spec t := by
  obtain ⟨h25, -, -, -, -, -, -, -, -⟩ := ZkExec.zk_schedule_seams _ _ _ _ z.hz
  have hk6 := z.wf.1.hk6
  rw [stZ_setup] at he ⊢
  have hx : extras.size = t.regions.size * (ptsLZ s ω).size := FlockDeploy.extraClaims_size he
  have hp : (ptsLZ s ω).size = s.spec.points := by simp [ptsLZ]
  exact FlockComplete.piopZk_ofCircuit (by omega) (by omega) (by rw [hx, hp, Nat.mul_comm])

/-- **Repetition `r`'s level-0 query positions are Ligerito's round `k₀ + 8` after its PIOP rounds**, counted from the
repetition's first round (`piopZk_roundsZ`). -/
theorem q0Zk_eq (z : ZkHidden.ZkTab t) (ω : Live s) (r : ℕ) {extras : Array _root_.Flock.Claim}
    (he : (stZ t).extra (ptsLZ s ω) = .ok extras) :
    _root_.Flock.positions (lv0Z z) ((Array.range (lv0Z z).q).map
      (liveCoin s ω (repAt s r + (FlockComplete.piopZk (stZ t) extras + z.sch.k0 + 8)))) = q0Zk s t ω r := by
  unfold q0Zk ligCoin repCoin ligOff
  rw [lv0Zk_eq z, z.hz, piopZk_roundsZ z he]
  dsimp only
  congr 2
  funext e
  congr 1
  omega

set_option maxHeartbeats 1000000 in
/-- **Repetition `r` read from the source opens level 0 as the honest repetition does** (the deployed
`repOpenRest_l0`, at our table): from the repetition's first round, where both runs answered by Core's coins return,
both open their level-0 commitment at `q0Zk`'s positions (`FinRep.repCut_open0`, the cut's PIOP at Core's coins by
`SrcPiopZ`; `FinRep.repPZk_open0`), so where the model admits Core's coins the opened rows and salts are the same
(`openP_l0Z_of`). -/
theorem repZ_l0_of {z : ZkHidden.ZkTab t} (hPi : SrcPiopZ s t z) (hc : CtxZ s t) {w : Claims.Flock.Wit}
    (hw : Traced t w) (c : Message × Live s) (cell : Claims.ZKMal.Masked.ExeCell) {n : ℕ}
    (hn : ¬ RefBeforeZ s t c.2 n) (hA : (tabZk z.table t).Admits (czZk s t z.table c)) (r : Fin 2) (dom : ByteArray)
    {cmC cmP : FlockComplete.Commit}
    (hC : cmC.rows = (Array.range (2 ^ (lv0Z z).d)).map (srcZk s t z c w cell 0).row0 ∧
      cmC.salts = (Array.range (2 ^ (lv0Z z).d)).map (srcZk s t z c w cell 0).salt0)
    (hP : cmP.rows = FlockComplete.encodeRowsZk (lv0Z z) z.tPad (FlockComplete.packed (trZ t w cell) (stZ t).m)
        ((maskTape cell).extra 0) ((maskTape cell).lanePad 0) ∧
      cmP.salts = (Array.range (2 ^ (lv0Z z).d)).map fun q => FlockComplete.fitBytes 192 ((maskTape cell).salt 0 0 0 q))
    {icC icP : FlockComplete.InnerCommit} {extras : Array _root_.Flock.Claim}
    (he : (stZ t).extra (ptsLZ s c.2) = .ok extras) (l : Array Hash.Msg) (hl : l.size = repAt s r.val)
    {pC pP : _root_.Flock.Zk.ZkProof} {tC tP : _root_.Flock.Transcript} {lC lP : Array Hash.Msg}
    (hcut : ((FlockComplete.repCut (FlockComplete.asksCut (liveCoin s c.2) n)
        Claims.ZKMal.Masked.hsE (stZ t) z.sch r.val dom cmC extras icC ((srcZk s t z c w cell 0).rep r.val)
        (priorZ s t c.2 r.val) (FlockComplete.MaskRank.masksOf #[t])[0]!).run
        (_root_.Flock.Transcript.init #[] dom)).go l = (.ok (pC, tC), lC))
    (hhon : ((FlockComplete.repPZk (FlockComplete.asksCut (liveCoin s c.2) n)
        Claims.ZKMal.Masked.hsE (stZ t) z.sch z.tPad r.val dom (trZ t w cell)
        (FlockComplete.packed (trZ t w cell) (stZ t).m) cmP extras (padsZ t z cell r.val) icP
        ((maskTape cell).extra 0) ((maskTape cell).lanePad 0) ((maskTape cell).salt 0 r.val)
        ((maskTape cell).nonce 0 r.val) (priorZ s t c.2 r.val) (FlockComplete.MaskRank.masksOf #[t])[0]!).run
        (_root_.Flock.Transcript.init #[] dom)).go l = (.ok (pP, tP), lP)) :
    pC.proof.ligerito.initialProof.rows = pP.proof.ligerito.initialProof.rows ∧
      pC.proof.ligerito.initialProof.salts = pP.proof.ligerito.initialProof.salts := by
  obtain ⟨-, -, hsm, hk0, -, ⟨hn7, hL2, -⟩, hlv, -, -⟩ := ZkExec.zk_schedule_seams _ _ _ _ z.hz
  obtain ⟨hm, hv⟩ := hPi hc w hw c cell n hn r extras he
  have hnz : z.sch.n ≠ 0 := by rw [hn7, hsm]; omega
  have hQC := Claims.ZKMal.Masked.FinRep.repCut_open0 (coin := liveCoin s c.2) (n := n) (resp := liveAnswers s c.2)
    (fun _ => rfl) _root_.Flock.Sha512.hash (stZ t) z.sch r.val dom cmC extras icC _ _ _ _ _ hm hnz hk0
    ((hlv 0 (by omega)).q_ne_zero) rfl (by rw [hl]; exact hv) hcut
  have hQP := Claims.ZKMal.Masked.FinRep.repPZk_open0 (liveAnswers s c.2) _root_.Flock.Sha512.hash (stZ t) z.sch
    z.tPad r.val dom _ _ cmP extras _ icP _ _ _ _ _ _ hm hnz hk0 hL2 (fun i hi => (hlv i hi).q_ne_zero) rfl
    (Claims.ZKMal.Masked.FinRep.repPZk_cut (coin := liveCoin s c.2) (n := n) (fun _ => rfl) _ _ _ _ _ _ _ _ _ _ _
      _ _ _ _ _ _ _ (_root_.Flock.Transcript.init #[] dom) l _ lP hhon)
  have hq : _root_.Flock.positions (lv0Z z) ((Array.range (lv0Z z).q).map
      (FlockComplete.coinOf (liveAnswers s c.2 (l.size + (FlockComplete.piopZk (stZ t) extras + z.sch.k0 + 8))))) =
      q0Zk s t c.2 r.val := by
    rw [hl]
    exact q0Zk_eq z c.2 r.val he
  rw [hq] at hQC hQP
  rw [hQC, hQP]
  exact openP_l0Z_of z c w cell hA r hC hP _

/-- **Level 0's opened rows and salts read from the source are the honest repetition's** (`RepL0Z`; the deployed
`repOpenRest_l0`, at our table): with no refusal seen the model admits Core's coins (`admitsZ_of`), `fill0Z`'s rows and
salts are the source's, and the honest commitment's are `encodeRowsZk`'s and the tape's level-0 salts fitted to
`hm96-sha512/v1`'s 192 bytes (`commitRowsP_rows`, `FinRep.commitRowsP_salts`, `merkle_ctxZ`), so `repZ_l0_of`. -/
theorem repL0Z (z : ZkHidden.ZkTab t) : RepL0Z s t z := by
  intro w c cell r dom cm0 extras ic l hC p q tr l' hp hq _
  obtain ⟨hc, hw, hn, hr, hcm, -, hex, hl⟩ := hC
  have hms : (stZ t).merkle.saltBytes = 192 := by rw [merkle_ctxZ hc]; rfl
  unfold FlockComplete.commitPZk at hcm
  have hP : cm0.rows = FlockComplete.encodeRowsZk (lv0Z z) z.tPad (FlockComplete.packed (trZ t w cell) (stZ t).m)
        ((maskTape cell).extra 0) ((maskTape cell).lanePad 0) ∧
      cm0.salts = (Array.range (2 ^ (lv0Z z).d)).map fun q =>
        FlockComplete.fitBytes 192 ((maskTape cell).salt 0 0 0 q) := by
    refine ⟨FlockComplete.L0.commitRowsP_rows hcm, ?_⟩
    rw [Claims.ZKMal.Masked.FinRep.commitRowsP_salts hcm, hms]
  unfold repCZ at hp
  unfold repHZ at hq
  exact repZ_l0_of (srcPiopZ z) hc hw c cell hn (admitsZ_of hc z c hn) ⟨r, hr⟩ dom ⟨rfl, rfl⟩ hP hex l hl hp hq

end FlockArgument.Masked
