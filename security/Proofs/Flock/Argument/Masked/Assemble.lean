import Proofs.Flock.Argument.Masked.Sources.Commit
import Proofs.Flock.Argument.Masked.Stops
import Proofs.Flock.Claims.ZK.SimSession
import Proofs.Flock.Claims.ZK.SimPiopOf
import Proofs.Flock.Claims.ZK.FinExe

/-!
# The reading's session sends the honest session's bodies (`AssembleZ`)

The deployed `simSession_of` at our table. A repetition read from the source sends what the honest one sends, its
proof but the final-only data aside (`repZ_nf`): the cut's repetition reads level 0's commitment only through its cap
and tree and the pads commitment only through its size, root and tree (`FinRep.repCut_eraseC`, `repCut_eraseIS`), so
at commitments equal but their rows, salts and columns (`SrcCommitZ`) it is the first hybrid (`repCut_mix0`), and the
three hybrid steps are `SrcPiopZ`, `SrcLigZ` and `SrcInnerZ` through the x-free cores (`repMix_zero_one`,
`LigLock.repMix_one_two`, `SimInner.repMix_eq`) to the honest repetition (`repMix3_eq`).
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

set_option maxHeartbeats 1000000 in
/-- **Repetition `r` read from the source runs as the honest repetition up to `eraseZ`**, from its first round, at
commitments equal but what only the final message reads (the deployed `repCut_erased`, at our table). -/
theorem repZ_erased {z : ZkHidden.ZkTab t} (hP : SrcPiopZ s t z) (hL : SrcLigZ s t z) (hI : SrcInnerZ s t z)
    (hc : CtxZ s t) {w : Claims.Flock.Wit} (hw : Traced t w) (c : Message × Live s)
    (cell : Claims.ZKMal.Masked.ExeCell) {n : ℕ} (hn : ¬ RefBeforeZ s t c.2 n) (r : Fin 2) (dom : ByteArray)
    {cmC cmP : FlockComplete.Commit} (hcm : FlockComplete.eraseC cmC = FlockComplete.eraseC cmP)
    {icC icP : FlockComplete.InnerCommit} (hic : FlockComplete.eraseIC icC = FlockComplete.eraseIC icP)
    {extras : Array _root_.Flock.Claim} (he : (stZ t).extra (ptsLZ s c.2) = .ok extras) (l : Array Hash.Msg)
    (hl : l.size = repAt s r.val) :
    (((FlockComplete.eraseZ <$> FlockComplete.repCut (FlockComplete.asksCut (liveCoin s c.2) n)
        Claims.ZKMal.Masked.hsE (stZ t) z.sch r.val dom cmC extras icC ((srcZk s t z c w cell 0).rep r.val)
        (priorZ s t c.2 r.val) (FlockComplete.MaskRank.masksOf #[t])[0]!).run
        (_root_.Flock.Transcript.init #[] dom)).go l) =
      (((FlockComplete.eraseZ <$> FlockComplete.repPZk (FlockComplete.asksCut (liveCoin s c.2) n)
        Claims.ZKMal.Masked.hsE (stZ t) z.sch z.tPad r.val dom (trZ t w cell)
        (FlockComplete.packed (trZ t w cell) (stZ t).m) cmP extras (padsZ t z cell r.val) icP
        ((maskTape cell).extra 0) ((maskTape cell).lanePad 0) ((maskTape cell).salt 0 r.val)
        ((maskTape cell).nonce 0 r.val) (priorZ s t c.2 r.val) (FlockComplete.MaskRank.masksOf #[t])[0]!).run
        (_root_.Flock.Transcript.init #[] dom)).go l) := by
  have hcap : cmC.cap = (FlockComplete.eraseC cmP).cap := by
    have e := congrArg FlockComplete.Commit.cap hcm
    exact e
  have hlay : cmC.layers = (FlockComplete.eraseC cmP).layers := by
    have e := congrArg FlockComplete.Commit.layers hcm
    exact e
  have hn' : icC.ch.size = (FlockComplete.eraseIC icP).ch.size := by
    have e := congrArg (fun ic => ic.ch.size) hic
    simpa [FlockComplete.eraseIC] using e
  have hroot : icC.root = (FlockComplete.eraseIC icP).root := by
    have e := congrArg FlockComplete.InnerCommit.root hic
    exact e
  have hlayP : icC.layers = (FlockComplete.eraseIC icP).layers := by
    have e := congrArg FlockComplete.InnerCommit.layers hic
    exact e
  have hnonce : (maskTape cell).nonce 0 r.val = fun _ _ => 0 := rfl
  rw [Claims.ZKMal.Masked.FinRep.repCut_eraseC _ _ _ _ _ _ hcap hlay,
    Claims.ZKMal.Masked.FinRep.repCut_eraseIS _ _ _ _ _ _ _ _ hn' hroot hlayP rfl,
    ← Claims.ZKMal.Masked.repCut_mix0 (tPad := z.tPad) (tr := trZ t w cell)
      (t := FlockComplete.packed (trZ t w cell) (stZ t).m) (pads := padsZ t z cell r.val)
      (extra := (maskTape cell).extra 0) (lanePad := (maskTape cell).lanePad 0)
      (salt := (maskTape cell).salt 0 r.val) (nonce := (maskTape cell).nonce 0 r.val)]
  obtain ⟨hm, hv⟩ := hP hc w hw c cell n hn r extras he
  rw [hnonce]
  rw [FlockComplete.repMix_zero_one _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _
      (FlockComplete.piopCut_alike _ _ _ _ _ _ _ _ _ _ _ _ hm _ l (by rw [hl]; exact hv)).eq,
    FlockComplete.LigLock.repMix_one_two _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _
      fun zp lp ss T sws t' l' hp => FlockComplete.LigLock.ligeritoCut_alike _ n _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _
        (hL hc w hw c cell n hn r dom cmP icP extras he l hl zp lp ss T sws t' l' hp)]
  rw [← Claims.ZKMal.Masked.repMix3_eq (src := (srcZk s t z c w cell 0).rep r.val)]
  rw [FlockComplete.SimInner.repMix_eq 2 le_rfl, FlockComplete.SimInner.repMix_eq (2 + 1) (by omega)]
  refine FlockComplete.SimInner.go_bind_congr_r fun o t' l' ho => ?_
  rw [ite_eq_left le_rfl, ite_eq_right (by omega)]
  exact FlockComplete.SimInner.innerCut_alike (fun i i' e => by simp only [FlockComplete.eraseZ, e])
    (hI hc w hw c cell n hn r dom cmP icP extras he l hl o t' l' ho)

/-- **Repetition `r` read from the source sends what the honest repetition sends**, to the same transcript, from its
first round, at commitments equal but what only the final message reads (the deployed `repCut_nf`, at our table):
`repZ_erased` with the proofs forgotten. -/
theorem repZ_nf {z : ZkHidden.ZkTab t} (hP : SrcPiopZ s t z) (hL : SrcLigZ s t z) (hI : SrcInnerZ s t z)
    (hc : CtxZ s t) {w : Claims.Flock.Wit} (hw : Traced t w) (c : Message × Live s)
    (cell : Claims.ZKMal.Masked.ExeCell) {n : ℕ} (hn : ¬ RefBeforeZ s t c.2 n) (r : Fin 2) (dom : ByteArray)
    {cmC cmP : FlockComplete.Commit} (hcm : FlockComplete.eraseC cmC = FlockComplete.eraseC cmP)
    {icC icP : FlockComplete.InnerCommit} (hic : FlockComplete.eraseIC icC = FlockComplete.eraseIC icP)
    {extras : Array _root_.Flock.Claim} (he : (stZ t).extra (ptsLZ s c.2) = .ok extras) (l : Array Hash.Msg)
    (hl : l.size = repAt s r.val) :
    Claims.ZKMal.Masked.nf (((FlockComplete.repCut (FlockComplete.asksCut (liveCoin s c.2) n)
        Claims.ZKMal.Masked.hsE (stZ t) z.sch r.val dom cmC extras icC ((srcZk s t z c w cell 0).rep r.val)
        (priorZ s t c.2 r.val) (FlockComplete.MaskRank.masksOf #[t])[0]!).run
        (_root_.Flock.Transcript.init #[] dom)).go l) =
      Claims.ZKMal.Masked.nf (((FlockComplete.repPZk (FlockComplete.asksCut (liveCoin s c.2) n)
        Claims.ZKMal.Masked.hsE (stZ t) z.sch z.tPad r.val dom (trZ t w cell)
        (FlockComplete.packed (trZ t w cell) (stZ t).m) cmP extras (padsZ t z cell r.val) icP
        ((maskTape cell).extra 0) ((maskTape cell).lanePad 0) ((maskTape cell).salt 0 r.val)
        ((maskTape cell).nonce 0 r.val) (priorZ s t c.2 r.val) (FlockComplete.MaskRank.masksOf #[t])[0]!).run
        (_root_.Flock.Transcript.init #[] dom)).go l) := by
  rw [← Claims.ZKMal.Masked.nf_map FlockComplete.eraseZ, ← Claims.ZKMal.Masked.nf_map FlockComplete.eraseZ
    (FlockComplete.repPZk _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _)]
  exact congrArg Claims.ZKMal.Masked.nf (repZ_erased hP hL hI hc hw c cell hn r dom hcm hic he l hl)

/-! ## The session -/

section Session

open FlockComplete.JsonRT
open Claims.ZKMal.Masked (Both both_bind both_sends_bind both_rfl both_right forIn_both both_of_nf go_map)

/-- A run whose image under `e` is another's image is in step with it, their values equal under `e`. -/
theorem both_of_erase {α : Type} (e : α → α) {x y : FlockComplete.PS α} {l : Array Hash.Msg}
    (h : (e <$> x).go l = (e <$> y).go l) : Both (fun a b _ => e a = e b) (x.go l) (y.go l) := by
  rw [go_map, go_map] at h
  rcases ex : x.go l with ⟨rx, lx⟩
  rcases ey : y.go l with ⟨ry, ly⟩
  rw [ex, ey] at h
  simp only [Prod.mk.injEq] at h
  obtain ⟨h1, rfl⟩ := h
  refine ⟨rfl, ?_⟩
  cases rx <;> cases ry
  · trivial
  · cases h1
  · cases h1
  · simpa [Except.map] using h1

/-- **Two `mapM`s in step** up to `e`, each element's runs equal under `e`. -/
theorem both_mapM_list_erase {α β : Type} (f g : α → FlockComplete.PS β) (e : β → β) :
    ∀ (xs : List α), (∀ a ∈ xs, ∀ l, (e <$> f a).go l = (e <$> g a).go l) → ∀ l : Array Hash.Msg,
      Both (fun bs cs _ => bs.map e = cs.map e) ((xs.mapM f).go l) ((xs.mapM g).go l)
  | [], _, l => by
    simp only [List.mapM_nil, go_pure]
    exact ⟨rfl, rfl⟩
  | a :: xs, h, l => by
    rw [List.mapM_cons, List.mapM_cons]
    refine both_bind (both_of_erase e (h a List.mem_cons_self l)) fun b c l' hb => ?_
    refine both_bind (both_mapM_list_erase f g e xs (fun a' ha' => h a' (List.mem_cons_of_mem _ ha')) l')
      fun bs cs l'' hbs => ?_
    simp only [go_pure]
    refine ⟨rfl, ?_⟩
    show (b :: bs).map e = (c :: cs).map e
    rw [List.map_cons, List.map_cons, hb, hbs]

theorem both_mapM_array_erase {α β : Type} (f g : α → FlockComplete.PS β) (e : β → β) (xs : Array α)
    (h : ∀ a ∈ xs, ∀ l, (e <$> f a).go l = (e <$> g a).go l) (l : Array Hash.Msg) :
    Both (fun bs cs _ => bs.map e = cs.map e) ((xs.mapM f).go l) ((xs.mapM g).go l) := by
  rw [Array.mapM_eq_mapM_toList, Array.mapM_eq_mapM_toList]
  refine Claims.ZKMal.Masked.both_map _ _
    (both_mapM_list_erase f g e xs.toList (fun a ha => h a (Array.mem_toList_iff.1 ha)) l) ?_
  intro bs cs _ hbs
  show (bs.toArray).map e = (cs.toArray).map e
  rw [List.map_toArray, List.map_toArray, hbs]

/-- **`SessionZ` from the source parts** (`AssembleZ`; the deployed `simSession_of` at our table): the schedules, the
commitments from the source's leaves (`SrcCommitZ`), the link, and each repetition from its first round (`repZ_nf`),
repetition `1`'s prior points repetition `0`'s. -/
theorem sessionZ_of {z : ZkHidden.ZkTab t} (hC : SrcCommitZ s t z) (hP : SrcPiopZ s t z) (hL : SrcLigZ s t z)
    (hI : SrcInnerZ s t z) : SessionZ s t z := by
  intro hc w hw c cell n hn
  obtain ⟨htab, -, -, h25, h35, -, hk6, -⟩ := ctx_facts hc
  have hst : stZ t = _root_.Flock.Setup.ofCircuit t := stZ_setup t
  have htabs : (FlockDeploy.tabsOf #[t]).size = 1 := by simp [FlockDeploy.tabsOf]
  have hv : _root_.Flock.Zk.schedule (stZ t).wideLeaf (stZ t).m = .ok (z.sch, z.tPad) := by
    rw [hst]
    exact z.hz
  unfold cutZ runZ FlockComplete.sessionCut FlockComplete.sessionPZk
  refine both_sends_bind (both_rfl _ _) ?_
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
  refine both_sends_bind (both_right (both_mapM_array_erase _ _ FlockComplete.eraseC _ ?_ _)) ?_
  · intro i hi l
    rw [Array.mem_range] at hi
    obtain rfl : i = 0 := by omega
    rw [hsch, Claims.ZKMal.Masked.getElem!_range_map _ (by omega)]
    exact (hC hc w hw c cell l).1
  rintro cmsC cmsP l2 ⟨hcms, hB⟩
  have hl2 := Still.go (Still.mapM_array (fun i => Still.of_pureS (commitPZk_pureS _ _ _ _ _ _ _ _)) _) hB
  subst hl2
  obtain ⟨hcsz, -⟩ := Ret.go (Ret.mapM_array _ (fun _ _ => True) _ fun _ _ _ _ _ _ => trivial) hB
  have hroot : cmsC.map (fun c => FlockComplete.flat c.cap) = cmsP.map fun c => FlockComplete.flat c.cap := by
    have e := congrArg (fun a => a.map fun c => FlockComplete.flat c.cap) hcms
    simpa only [Array.map_map, Function.comp_def, FlockComplete.eraseC] using e
  rw [hroot]
  refine both_sends_bind (both_rfl _ _) ?_
  rintro c1 _ l3 ⟨rfl, hLk⟩
  rw [Claims.ZKMal.Masked.asksCut_link_go] at hLk
  have hn0 : ¬ n ≤ (#[] : Array Hash.Msg).size := by
    intro h
    simp only [h, ↓reduceIte] at hLk
    cases (Prod.mk.inj hLk).1
  simp only [hn0, ↓reduceIte] at hLk
  obtain ⟨hc1, rfl⟩ := Prod.mk.inj hLk
  cases hc1
  have hcm0 : FlockComplete.eraseC cmsC[0]! = FlockComplete.eraseC cmsP[0]! := by
    have hsC : 0 < cmsC.size := by
      have := congrArg Array.size hcms
      simp only [Array.size_map] at this
      rw [this, hcsz]
      simp [htabs]
    have hsP : 0 < cmsP.size := by rw [hcsz]; simp [htabs]
    have e := congrArg (fun a => a[0]!) hcms
    rwa [getElem!_pos _ 0 (by simpa using hsC), getElem!_pos _ 0 (by simpa using hsP), Array.getElem_map,
      Array.getElem_map, ← getElem!_pos cmsC 0 hsC, ← getElem!_pos cmsP 0 hsP] at e
  refine both_sends_bind (forIn_both _ _ _ (fun k bC bP l => bC.1 = bP.1 ∧ l.size = repAt s k ∧
      (k % 2 = 1 → FlockComplete.MaskRank.roundPoints t.m t.c.kLog bP.1.back! = ptsZ s t c.2 0)) ?_ ?_) ?_
  · rintro k a ⟨sC, pC⟩ ⟨sP, pP⟩ l ha ⟨hs, hl, hback⟩
    dsimp only at hs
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
    refine both_bind (both_right (both_of_erase FlockComplete.eraseIC ((hC hc w hw c cell l).2 ⟨k, hk'⟩))) ?_
    rintro icC icP l2 ⟨hic, e2⟩
    have hl2 := (Still.go (Still.of_pureS (innerCommitP_pureS _ _ _)) e2).symm
    subst hl2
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
    rw [htb, hpr _ hback]
    refine both_bind (both_of_nf (repZ_nf hP hL hI hc hw c cell hn ⟨k, hk'⟩ _ hcm0 hic hex l hl)) ?_
    rintro ⟨pfC, tC⟩ ⟨pfP, tP⟩ l3 ⟨htr, e3⟩
    dsimp only at htr
    subst htr
    have e3' := Claims.ZKMal.Masked.repPZk_cut (coin := liveCoin s c.2) (n := n) (resp := liveAnswers s c.2)
      (fun _ => rfl) Claims.ZKMal.Masked.hsE _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ (_root_.Flock.Transcript.init #[] _)
      l _ l3 e3
    obtain ⟨-, -, hsm, hk0, -, hdim, hlv, -, -⟩ := FlockSoundness.Discharge.ZkExec.zk_schedule_seams _ _ _ _ hv
    obtain ⟨hn7, hL2, -, -, -, -, -⟩ := hdim
    have hm : 14 ≤ (stZ t).m := by rw [hst]; show 14 ≤ t.m; omega
    obtain ⟨hl3, -, -, -⟩ := FlockComplete.repPZk_exact (hm := hm) (hn := by rw [hn7, hsm]; omega) (hk0 := hk0)
      (hL := hL2) (hq := fun i hi => (hlv i hi).q_ne_zero) (h := e3')
    have hx' : extras.size = s.spec.points * t.regions.size := by
      rw [show (FlockDeploy.tabsOf #[t])[0]! = _root_.Flock.Setup.ofCircuit t from hst] at hex
      rw [FlockComplete.JsonRT.extraClaims_size hex]
      simp [Nat.mul_comm]
    have hR := repRounds_eq hc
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
    refine ⟨_, _, rfl, rfl, rfl, ?_, fun hk1 => ?_⟩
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
  · refine ⟨rfl, ?_, fun h => absurd h (by decide)⟩
    simp [repAt]
  · rintro ⟨sC, pC⟩ ⟨sP, pP⟩ l4 -
    dsimp only
    exact (Still.bind (Claims.ZKMal.Masked.recordJson_still _ _ _ _ _) (fun _ => Still.pure _) l4).trans
      (Still.bind (Claims.ZKMal.Masked.recordJson_still _ _ _ _ _) (fun _ => Still.pure _) l4).symm

/-- **`AssembleZ`** (`sessionZ_of`). -/
theorem assembleZ (z : ZkHidden.ZkTab t) : AssembleZ s t z :=
  fun hC hP hL hI => sessionZ_of hC hP hL hI

/-- **`SessionZ` from the three source parts**, the commitments' part proved (`srcCommitZ`). -/
theorem sessionZ_of_sources (z : ZkHidden.ZkTab t) (hP : SrcPiopZ s t z) (hL : SrcLigZ s t z)
    (hI : SrcInnerZ s t z) : SessionZ s t z :=
  sessionZ_of (srcCommitZ z) hP hL hI

end Session

end FlockArgument.Masked
