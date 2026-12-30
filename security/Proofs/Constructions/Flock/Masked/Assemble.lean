module

public import Proofs.Constructions.Flock.Masked.Sources.Commit
public import Proofs.Constructions.Flock.Masked.Sources.Inner
public import Proofs.Constructions.Flock.Masked.Sources.Lig
public import Proofs.Constructions.Flock.Masked.Stops
public import Proofs.Flock.Claims.ZK.SimSession
public import Proofs.Flock.Claims.ZK.SimPiopOf
public import Proofs.Flock.Claims.ZK.FinExe

/-!
# The reading's session sends the honest session's bodies

The session read from the simulator's source and the honest session, walked together. `sessionBothZ`: they are in step
wherever their repetitions are. `sessionZ`: so they send the same bodies before a refusal is seen.
-/

@[expose] public section

namespace FlockArgument.Masked

open Verity Verity.Flock Verity.Flock.Argument FlockArgument FlockDeploy
open FlockSoundness FlockSoundness.Discharge FlockSoundness.Discharge.Composed FlockSoundness.Discharge.ZkEveryCoin
open FlockSoundness.Refine FlockSoundness.Model FlockSoundness.Discharge.ZkSession
open Rounds (Message History)

set_option synthInstance.maxSize 100000
set_option synthInstance.maxHeartbeats 1000000 -- instance search over the view's and the randomness's product types

variable {s : Setting} {t : _root_.Flock.Stmt}

set_option maxHeartbeats 1000000 in
/-- Before a round with no refusal seen, repetition `r` read from the source runs as the honest repetition up to what only
the final message reads (`eraseZ`), at commitments that agree up to the same. -/
theorem repZ_erased (hc : CtxZ s t) (z : ZkHidden.ZkTab t) {w : Claims.Flock.Wit} (hw : Traced t w)
    (c : Message × Live s) (cell : Claims.ZKMal.Masked.ExeCell) {n : ℕ} (hn : ¬ RefBeforeZ s t c.2 n) (r : Fin 2)
    (dom : ByteArray) {cmC cmP : FlockComplete.Commit} (hcm : FlockComplete.eraseC cmC = FlockComplete.eraseC cmP)
    {icC icP : FlockComplete.InnerCommit} (hic : FlockComplete.eraseIC icC = FlockComplete.eraseIC icP)
    {extras : Array _root_.Flock.Claim} (he : (stZ t).extra (ptsLZ s c.2) = .ok extras) (l : Array Hash.Msg)
    (hl : l.size = repAt s r.val) :
    ((FlockComplete.eraseZ <$> repCZ s z c w cell n r.val dom cmC extras icC).run
        (_root_.Flock.Transcript.init #[] dom)).go l =
      ((FlockComplete.eraseZ <$> repHZ s z c w cell n r.val dom cmP extras icP).run
        (_root_.Flock.Transcript.init #[] dom)).go l := by
  have hcap : cmC.cap = (FlockComplete.eraseC cmP).cap := by rw [← hcm]; rfl
  have hlay : cmC.layers = (FlockComplete.eraseC cmP).layers := by rw [← hcm]; rfl
  have hn' : icC.ch.size = (FlockComplete.eraseIC icP).ch.size := by rw [← hic]; simp [FlockComplete.eraseIC]
  have hroot : icC.root = (FlockComplete.eraseIC icP).root := by rw [← hic]; rfl
  have hlayP : icC.layers = (FlockComplete.eraseIC icP).layers := by rw [← hic]; rfl
  have hnonce : (maskTape cell).nonce 0 r.val = fun _ _ => 0 := rfl
  unfold repCZ repHZ
  rw [Claims.ZKMal.Masked.FinRep.repCut_eraseC _ _ _ _ _ _ hcap hlay,
    Claims.ZKMal.Masked.FinRep.repCut_eraseIS _ _ _ _ _ _ _ _ hn' hroot hlayP rfl,
    ← Claims.ZKMal.Masked.repCut_mix0 (tPad := z.tPad) (tr := trZ t w cell)
      (t := FlockComplete.packed (trZ t w cell) (stZ t).m) (pads := padsZ t z cell r.val)
      (extra := (maskTape cell).extra 0) (lanePad := (maskTape cell).lanePad 0)
      (salt := (maskTape cell).salt 0 r.val) (nonce := (maskTape cell).nonce 0 r.val)]
  obtain ⟨hm, hv⟩ := srcPiopZ hc z c w cell hn r he
  rw [hnonce]
  rw [FlockComplete.repMix_zero_one _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _
      (FlockComplete.piopCut_alike _ _ _ _ _ _ _ _ _ _ _ _ hm _ l (by rw [hl]; exact hv)).eq,
    FlockComplete.LigLock.repMix_one_two _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _
      fun zp lp ss T sws t' l' hp => FlockComplete.LigLock.ligeritoCut_alike _ n _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _
        (srcLigZ hc z c w cell hn r he hl hp)]
  rw [← Claims.ZKMal.Masked.repMix3_eq (src := (srcZk s t z c w cell 0).rep r.val)]
  rw [FlockComplete.SimInner.repMix_eq 2 le_rfl, FlockComplete.SimInner.repMix_eq (2 + 1) (by omega)]
  refine FlockComplete.SimInner.go_bind_congr_r fun o t' l' ho => ?_
  rw [ite_eq_left le_rfl, ite_eq_right (by omega)]
  exact FlockComplete.SimInner.innerCut_alike (fun i i' e => by simp only [FlockComplete.eraseZ, e])
    (srcInnerZ hc z c hw cell hn r he hl ho)

/-- The honest level-0 commitment with the source's rows and salts by tree position. -/
noncomputable def fill0Z (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) (c : Message × Live s)
    (w : Claims.Flock.Wit) (cell : Claims.ZKMal.Masked.ExeCell) (cm : FlockComplete.Commit) : FlockComplete.Commit :=
  { cm with rows := (Array.range (2 ^ (z.sch.levels.getD 0 default).d)).map (srcZk s t z c w cell 0).row0,
            salts := (Array.range (2 ^ (z.sch.levels.getD 0 default).d)).map (srcZk s t z c w cell 0).salt0 }

/-- The width of a repetition's pads tree. -/
abbrev padsNZ (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) : ℕ :=
  ((layZ t z).len + _root_.Flock.Zk.K_PAD).nextPowerOfTwo * 2 ^ _root_.Flock.Zk.INNER_LOG_INV_RATE

/-- The honest pads commitment of repetition `r` with the source's columns and salts. -/
noncomputable def fillPZ (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) (c : Message × Live s)
    (w : Claims.Flock.Wit) (cell : Claims.ZKMal.Masked.ExeCell) (r : ℕ) (ic : FlockComplete.InnerCommit) :
    FlockComplete.InnerCommit :=
  { ic with ch := (Array.range (padsNZ t z)).map ((srcZk s t z c w cell 0).rep r).ch,
            cm := (Array.range (padsNZ t z)).map ((srcZk s t z c w cell 0).rep r).cm,
            salts := (Array.range (padsNZ t z)).map ((srcZk s t z c w cell 0).rep r).padSalt }

/-- Level 0's commitment from the source is the honest one with the source's rows and salts. -/
theorem commit0Cut_fillZ (hc : CtxZ s t) (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) :
    FlockComplete.commit0Cut Claims.ZKMal.Masked.hsE (stZ t).merkle (z.sch.levels.getD 0 default)
        (srcZk s t z c w cell 0) = fill0Z s t z c w cell <$> commitHZ Claims.ZKMal.Masked.hsE z w cell := by
  have e := (srcCommitZ hc z c w cell).1
  rw [FlockComplete.commit0Cut_leaf0 Claims.ZKMal.Masked.hsE _ _ (src := srcZk s t z c w cell 0) rfl]
  have hf : (fun cm : FlockComplete.Commit => { cm with
      rows := (Array.range (2 ^ (z.sch.levels.getD 0 default).d)).map (srcZk s t z c w cell 0).row0
      salts := (Array.range (2 ^ (z.sch.levels.getD 0 default).d)).map (srcZk s t z c w cell 0).salt0 }) =
      fill0Z s t z c w cell ∘ FlockComplete.eraseC := rfl
  rw [hf, comp_map, e, ← comp_map]
  rfl

/-- Repetition `r`'s pads commitment from the source is the honest one with the source's columns and salts. -/
theorem padsTreeCut_fillZ (hc : CtxZ s t) (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) (r : Fin 2) :
    FlockComplete.padsTreeCut Claims.ZKMal.Masked.hsE (padsNZ t z) ((srcZk s t z c w cell 0).rep r.val) =
      fillPZ s t z c w cell r.val <$> commitPadsZ Claims.ZKMal.Masked.hsE z cell r.val := by
  have e := (srcCommitZ hc z c w cell).2 r
  rw [FlockComplete.padsTreeCut_leaf Claims.ZKMal.Masked.hsE _ (src := (srcZk s t z c w cell 0).rep r.val) rfl]
  have hf : (fun ic : FlockComplete.InnerCommit => { ic with
      ch := (Array.range (padsNZ t z)).map ((srcZk s t z c w cell 0).rep r.val).ch
      cm := (Array.range (padsNZ t z)).map ((srcZk s t z c w cell 0).rep r.val).cm
      salts := (Array.range (padsNZ t z)).map ((srcZk s t z c w cell 0).rep r.val).padSalt }) =
      fillPZ s t z c w cell r.val ∘ FlockComplete.eraseIC := rfl
  rw [hf, comp_map, e, ← comp_map]
  rfl

section Session

open FlockComplete.JsonRT
open Claims.ZKMal.Masked (Both both_bind both_rfl both_right forIn_both both_of_nf both_of_map_eq both_mapM_array
  go_map)

/-- Two runs in step under `P` are in step under any consequence of `P`. -/
theorem both_mono {α β : Type} {P Q : α → β → Array Hash.Msg → Prop} {x : Except String α × Array Hash.Msg}
    {y : Except String β × Array Hash.Msg} (h : Both P x y) (hPQ : ∀ a b l, P a b l → Q a b l) : Both Q x y := by
  obtain ⟨hl, hr⟩ := h
  rcases x with ⟨rx, lx⟩
  rcases y with ⟨ry, ly⟩
  dsimp only at hl hr ⊢
  refine ⟨hl, ?_⟩
  cases rx <;> cases ry
  · trivial
  · exact hr.elim
  · exact hr.elim
  · exact hPQ _ _ _ hr

/-- Two runs bound after two runs in step send the same bodies, and under `E` return the same value or neither returns,
where the continuations do. -/
theorem sendsE_bind {α β γ : Type} {P : α → β → Array Hash.Msg → Prop} {E : Prop} {x : FlockComplete.PS α}
    {y : FlockComplete.PS β} {f : α → FlockComplete.PS γ} {g : β → FlockComplete.PS γ} {l : Array Hash.Msg}
    (h : Both P (x.go l) (y.go l))
    (hfg : ∀ a b l', P a b l' → ((f a).go l').2 = ((g b).go l').2 ∧
      (E → ((f a).go l').1.toOption = ((g b).go l').1.toOption)) :
    ((x >>= f).go l).2 = ((y >>= g).go l).2 ∧ (E → ((x >>= f).go l).1.toOption = ((y >>= g).go l).1.toOption) := by
  rw [FlockComplete.go_bind, FlockComplete.go_bind]
  obtain ⟨hl, hr⟩ := h
  rcases ex : x.go l with ⟨rx, lx⟩
  rcases ey : y.go l with ⟨ry, ly⟩
  rw [ex, ey] at hl hr
  dsimp only at hl hr ⊢
  subst hl
  cases rx <;> cases ry
  · exact ⟨rfl, fun _ => rfl⟩
  · exact hr.elim
  · exact hr.elim
  · exact hfg _ _ _ hr

/-- Where each repetition read from the source sends the honest one's bodies and returns its transcript, and under `E`
its proof, the reading's session sends the honest session's bodies, and under `E` returns what it returns. -/
theorem sessionBothZ (hc : CtxZ s t) (z : ZkHidden.ZkTab t) {w : Claims.Flock.Wit} (c : Message × Live s)
    (cell : Claims.ZKMal.Masked.ExeCell) (n : ℕ) (E : Prop)
    (hrep : ∀ k < 2, ∀ (dom : ByteArray) (cm : FlockComplete.Commit) (ic : FlockComplete.InnerCommit)
      (extras : Array _root_.Flock.Claim) (l : Array Hash.Msg),
      commitHZ Claims.ZKMal.Masked.hsV z w cell = .ok cm → commitPadsZ Claims.ZKMal.Masked.hsV z cell k = .ok ic →
      (stZ t).extra (ptsLZ s c.2) = .ok extras → l.size = repAt s k →
      Both (fun a b _ => a.2 = b.2 ∧ (E → a.1 = b.1))
        (((repCZ s z c w cell n k dom (fill0Z s t z c w cell cm) extras (fillPZ s t z c w cell k ic)).run
          (_root_.Flock.Transcript.init #[] dom)).go l)
        (((repHZ s z c w cell n k dom cm extras ic).run (_root_.Flock.Transcript.init #[] dom)).go l)) :
    (cutZ s t z c w cell n).2 = (runZ s t c w cell n).2 ∧
      (E → (cutZ s t z c w cell n).1.toOption = (runZ s t c w cell n).1.toOption) := by
  obtain ⟨htab, -, -, h25, h35, -, hk6, -⟩ := ctx_facts hc
  have hst : stZ t = _root_.Flock.Setup.ofCircuit t := stZ_setup t
  have htabs : (FlockDeploy.tabsOf #[t]).size = 1 := by simp [FlockDeploy.tabsOf]
  have hv : _root_.Flock.Zk.schedule (stZ t).wideLeaf (stZ t).m = .ok (z.sch, z.tPad) := by
    rw [hst]
    exact z.hz
  unfold cutZ runZ FlockComplete.sessionCut FlockComplete.sessionPZk
  refine sendsE_bind (both_rfl _ _) ?_
  rintro schs _ l1 ⟨rfl, hA⟩
  obtain ⟨hssz, hsf⟩ := Ret.go (Ret.mapM_array _ (fun st' v => _root_.Flock.Zk.schedule st'.wideLeaf st'.m = .ok v) _
    fun a _ => Ret.monadLift (_root_.Flock.Zk.schedule a.wideLeaf a.m)) hA
  have hl1 := Still.go (Still.mapM_array (fun a l => by rw [monadLift_go]) _) hA
  subst hl1
  have hsch : schs[0]! = (z.sch, z.tPad) := by
    have h1 := hsf 0 (by omega) (by omega)
    have e : (FlockDeploy.tabsOf #[t])[0] = stZ t := by
      show _ = (FlockDeploy.tabsOf #[t])[0]!
      rw [getElem!_pos _ 0 (by omega)]
    rw [e, hv] at h1
    rw [getElem!_pos schs 0 (by omega)]
    exact (Except.ok.inj h1).symm
  dsimp only
  refine sendsE_bind (both_right (both_mapM_array _ _ (fill0Z s t z c w cell) _ ?_ _)) ?_
  · intro i hi l
    rw [Array.mem_range] at hi
    obtain rfl : i = 0 := by omega
    rw [hsch, Claims.ZKMal.Masked.getElem!_range_map _ (by omega)]
    exact congrArg (fun x => x.go l) (commit0Cut_fillZ hc z c w cell)
  rintro cmsC cmsP l2 ⟨rfl, hB⟩
  have hl2 := Still.go (Still.mapM_array (fun i => Still.of_pureS (commitPZk_pureS _ _ _ _ _ _ _ _)) _) hB
  subst hl2
  obtain ⟨hcsz, hcv⟩ := Ret.go (Ret.mapM_array _ (fun i v => FlockComplete.commitPZk Claims.ZKMal.Masked.hsV
      (FlockDeploy.tabsOf #[t])[i]!.merkle (schs[i]!.1.levels.getD 0 default) schs[i]!.2
      ((Array.range (FlockDeploy.tabsOf #[t]).size).map fun i =>
        FlockComplete.packed (FlockComplete.tracesOf #[t] (maskWZ t w cell))[i]! (FlockDeploy.tabsOf #[t])[i]!.m)[i]!
      ((maskTape cell).extra i) ((maskTape cell).lanePad i) ((maskTape cell).salt i 0 0) = .ok v) _
    fun _ _ => Ret.of_pureS (commitPZk_pureS _ _ _ _ _ _ _ _) fun _ h => h) hB
  have hsP : 0 < cmsP.size := by rw [hcsz]; simp [htabs]
  have hcmV : commitHZ Claims.ZKMal.Masked.hsV z w cell = .ok cmsP[0]! := by
    have h0 := hcv 0 (by simp [htabs]) hsP
    rw [getElem!_pos cmsP 0 hsP]
    simp only [Array.getElem_range] at h0
    rwa [hsch, Claims.ZKMal.Masked.getElem!_range_map _ (by omega)] at h0
  have hC0 : (cmsP.map (fill0Z s t z c w cell))[0]! = fill0Z s t z c w cell cmsP[0]! := by
    rw [getElem!_pos _ 0 (by simpa using hsP), Array.getElem_map, ← getElem!_pos cmsP 0 hsP]
  have hroot : (cmsP.map (fill0Z s t z c w cell)).map (fun c => FlockComplete.flat c.cap) =
      cmsP.map fun c => FlockComplete.flat c.cap := by
    rw [Array.map_map]
    rfl
  rw [hroot]
  refine sendsE_bind (both_rfl _ _) ?_
  rintro c1 _ l3 ⟨rfl, hLk⟩
  rw [Claims.ZKMal.Masked.asksCut_link_go] at hLk
  have hn0 : ¬ n ≤ (#[] : Array Hash.Msg).size := by
    intro h
    simp only [h, ↓reduceIte] at hLk
    cases (Prod.mk.inj hLk).1
  simp only [hn0, ↓reduceIte] at hLk
  obtain ⟨hc1, rfl⟩ := Prod.mk.inj hLk
  cases hc1
  refine sendsE_bind (forIn_both _ _ _ (fun k bC bP l => bC.1 = bP.1 ∧ (E → bC.2 = bP.2) ∧ l.size = repAt s k ∧
      (k % 2 = 1 → FlockComplete.MaskRank.roundPoints t.m t.c.kLog bP.1.back! = ptsZ s t c.2 0)) ?_ ?_) ?_
  · rintro k a ⟨sC, pC⟩ ⟨sP, pP⟩ l ha ⟨hs, hp, hl, hback⟩
    dsimp only at hs hp
    subst hs
    obtain ⟨hk, rfl⟩ := Array.getElem?_eq_some_iff.1 ha
    have hk' : k < 2 := by rw [FlockDeploy.repStreams_size, htab] at hk; exact hk
    rw [FlockDeploy.repStreams_getElem _ hk]
    dsimp only
    rw [show k / 2 = 0 by omega, show k % 2 = k by omega]
    rw [hsch]
    dsimp only
    refine both_bind (both_rfl _ _) ?_
    rintro extras _ l1 ⟨rfl, e1⟩
    rw [monadLift_go] at e1
    obtain ⟨hex, rfl⟩ := Prod.mk.inj e1
    refine both_bind (both_right (both_of_map_eq
      (congrArg (fun x => x.go l) (padsTreeCut_fillZ hc z c w cell ⟨k, hk'⟩)))) ?_
    rintro icC icP l2 ⟨rfl, e2⟩
    have hl2 := (Still.go (Still.of_pureS (innerCommitP_pureS _ _ _)) e2).symm
    subst hl2
    have hicV : commitPadsZ Claims.ZKMal.Masked.hsV z cell k = .ok icP :=
      Ret.of_pureS (innerCommitP_pureS _ _ _) (fun _ h => h) _ _ _ e2
    have htb : ((Array.range (FlockDeploy.tabsOf #[t]).size).map fun i =>
        FlockComplete.packed (FlockComplete.tracesOf #[t] (maskWZ t w cell))[i]! (FlockDeploy.tabsOf #[t])[i]!.m)[0]! =
          FlockComplete.packed (trZ t w cell) (stZ t).m :=
      Claims.ZKMal.Masked.getElem!_range_map _ (by omega)
    have hpr : ∀ (sts : Array (Array _root_.Flock.Round)), (k % 2 = 1 →
        FlockComplete.MaskRank.roundPoints t.m t.c.kLog sts.back! = ptsZ s t c.2 0) →
        FlockComplete.priorOf (stZ t) sts k = priorZ s t c.2 k := fun sts h => by
      unfold FlockComplete.priorOf priorZ
      by_cases h1 : k = 1
      · simp only [h1, ↓reduceIte]
        rw [hst]
        exact h (by omega)
      · simp only [h1, ↓reduceIte]
    rw [htb, hpr _ hback, hC0]
    refine both_bind (both_right (hrep k hk' _ _ icP extras l hcmV hicV hex hl)) ?_
    rintro ⟨pfC, tC⟩ ⟨pfP, tP⟩ l3 ⟨⟨htr, hpf⟩, e3⟩
    dsimp only at htr hpf
    subst htr
    have e3' := Claims.ZKMal.Masked.repPZk_cut (coin := liveCoin s c.2) (n := n) (resp := liveAnswers s c.2)
      (fun _ => rfl) Claims.ZKMal.Masked.hsE _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ (_root_.Flock.Transcript.init #[] _)
      l _ l3 e3
    obtain ⟨-, -, hsm, hk0, -, hdim, hlv, -, -⟩ := FlockSoundness.Discharge.ZkExec.zk_schedule_seams _ _ _ _ hv
    obtain ⟨hn7, hL2, -, -, -, -, -⟩ := hdim
    have hm : 14 ≤ (stZ t).m := by rw [hst]; show 14 ≤ t.m; omega
    obtain ⟨hl3, -, -, -⟩ := FlockComplete.repPZk_exact (hm := hm) (hn := by rw [hn7, hsm]; omega) (hk0 := hk0)
      (hL := hL2) (hq := fun i hi => (hlv i hi).q_ne_zero) (h := e3')
    have hx' := extras_size hex
    have hR := repRounds_ctx hc
    have e6 : (_root_.Flock.Setup.ofCircuit t).fold.kLog = t.c.kLog := rfl
    have e7 : (_root_.Flock.Setup.ofCircuit t).m = t.m := rfl
    have e8 : (_root_.Flock.Setup.ofCircuit t).kLog = t.c.kLog := rfl
    have hl3' : l3.size = l.size + (3 + (t.m - 6) + (3 + (t.c.kLog - 6)) + (3 + extras.size)) +
        (z.sch.k0 + 7 + 11 * (z.sch.levels.size - 1)) + 4 := by
      rw [hl3]
      unfold FlockComplete.piopZk
      rw [hst, e6, e7]
    simp only [go_pure]
    refine ⟨rfl, ?_⟩
    dsimp only
    refine ⟨_, _, rfl, rfl, rfl, fun hE => by rw [hp hE, hpf hE], ?_, fun hk1 => ?_⟩
    · have e := FlockComplete.ZkTables.repRoundsT_eq (spec := s.spec) (st := t) (v := (z.sch, z.tPad)) z.hz hx'
      unfold FlockComplete.ZkTables.repRoundsT at e
      dsimp only at e
      rw [hl3', hl]
      simp only [repAt]
      rw [Nat.add_mul, Nat.one_mul]
      omega
    · obtain rfl : k = 0 := by omega
      rw [Array.back!_push]
      have hpts := FlockComplete.ZkTables.repPZk_points (hm := hm) (hk := by rw [hst]; exact hk6) (h := e3')
        (hsz := by rw [hl3', hst, e7, e8]; omega)
      rw [hst, e7, e8] at hpts
      unfold ptsZ
      rw [← hl] at *
      exact hpts
  · refine ⟨rfl, fun _ => rfl, ?_, fun h => absurd h (by decide)⟩
    simp [repAt]
  · rintro ⟨sC, pC⟩ ⟨sP, pP⟩ l4 ⟨hs, hp, -⟩
    dsimp only at hs hp ⊢
    subst hs
    refine ⟨(Still.bind (Claims.ZKMal.Masked.recordJson_still _ _ _ _ _) (fun _ => Still.pure _) l4).trans
      (Still.bind (Claims.ZKMal.Masked.recordJson_still _ _ _ _ _) (fun _ => Still.pure _) l4).symm, fun hE => ?_⟩
    rw [hp hE]

/-- Before a refusal is seen a repetition's two runs, from the source at the filled commitments and the honest one, have
one erasure. -/
theorem repZ_filled (hc : CtxZ s t) (z : ZkHidden.ZkTab t) {w : Claims.Flock.Wit} (hw : Traced t w)
    (c : Message × Live s) (cell : Claims.ZKMal.Masked.ExeCell) {n : ℕ} (hn : ¬ RefBeforeZ s t c.2 n) {k : ℕ}
    (hk : k < 2) (dom : ByteArray) {cm : FlockComplete.Commit} {ic : FlockComplete.InnerCommit}
    {extras : Array _root_.Flock.Claim} (hex : (stZ t).extra (ptsLZ s c.2) = .ok extras) {l : Array Hash.Msg}
    (hcm : commitHZ Claims.ZKMal.Masked.hsV z w cell = .ok cm)
    (hic : commitPadsZ Claims.ZKMal.Masked.hsV z cell k = .ok ic) (hl : l.size = repAt s k) :
    ((FlockComplete.eraseZ <$> repCZ s z c w cell n k dom (fill0Z s t z c w cell cm) extras
        (fillPZ s t z c w cell k ic)).run (_root_.Flock.Transcript.init #[] dom)).go l =
      ((FlockComplete.eraseZ <$> repHZ s z c w cell n k dom cm extras ic).run
        (_root_.Flock.Transcript.init #[] dom)).go l := by
  unfold commitHZ at hcm
  unfold commitPadsZ at hic
  have h1 := congrArg (·.go #[]) (srcCommitZ hc z c w cell).1
  have h2 := congrArg (·.go #[]) ((srcCommitZ hc z c w cell).2 ⟨k, hk⟩)
  rw [commit0Cut_fillZ hc z c w cell, Functor.map_map] at h1
  rw [padsTreeCut_fillZ hc z c w cell ⟨k, hk⟩, Functor.map_map] at h2
  simp only [go_map] at h1 h2
  rw [Claims.ZKMal.Masked.commitPZk_quiet _ _ _ _ _ _ _ #[], hcm] at h1
  rw [FlockComplete.innerCommitP_quiet _ _ _ #[], hic] at h2
  simp only [Except.map, Prod.mk.injEq, Except.ok.injEq] at h1 h2
  exact repZ_erased hc z hw c cell hn ⟨k, hk⟩ dom h1.1 h2.1 hex l hl

/-- Before a refusal is seen the two sessions, stopped after round `n`, send the same bodies. -/
theorem sessionZ (hc : CtxZ s t) (z : ZkHidden.ZkTab t) {w : Claims.Flock.Wit} (hw : Traced t w)
    (c : Message × Live s) (cell : Claims.ZKMal.Masked.ExeCell) {n : ℕ} (hn : ¬ RefBeforeZ s t c.2 n) :
    (cutZ s t z c w cell n).2 = (runZ s t c w cell n).2 := by
  refine (sessionBothZ hc z c cell n False fun k hk dom cm ic extras l hcm hic hex hl => ?_).1
  have h := congrArg Claims.ZKMal.Masked.nf (repZ_filled hc z hw c cell hn hk dom hex hcm hic hl)
  rw [Claims.ZKMal.Masked.nf_map, Claims.ZKMal.Masked.nf_map] at h
  exact both_mono (both_of_nf h) fun _ _ _ h => ⟨h.1, False.elim⟩

end Session

end FlockArgument.Masked
