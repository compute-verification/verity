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

/-! ## The source's commitments -/

/-- The honest level-0 commitment with the source's rows and salts by tree position: what the source's commitment is
(`SrcCommitZ`, `commit0Cut_leaf0`). -/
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

/-- **Level 0's commitment from the source** is the honest one with the source's rows and salts: `commit0Cut` reads the
source's leaves for the tree and its rows and salts for the rest (`commit0Cut_leaf0`), and the tree is the honest one's
(`SrcCommitZ`, erased; `eraseC` forgets only the rows and salts). -/
theorem commit0Cut_fillZ {z : ZkHidden.ZkTab t} (hC : SrcCommitZ s t z) (hc : CtxZ s t) {w : Claims.Flock.Wit}
    (hw : Traced t w) (c : Message × Live s) (cell : Claims.ZKMal.Masked.ExeCell) :
    FlockComplete.commit0Cut Claims.ZKMal.Masked.hsE (stZ t).merkle (z.sch.levels.getD 0 default)
        (srcZk s t z c w cell 0) =
      fill0Z s t z c w cell <$> FlockComplete.commitPZk Claims.ZKMal.Masked.hsE (stZ t).merkle
        (z.sch.levels.getD 0 default) z.tPad (FlockComplete.packed (trZ t w cell) (stZ t).m) ((maskTape cell).extra 0)
        ((maskTape cell).lanePad 0) ((maskTape cell).salt 0 0 0) := by
  have e := FlockComplete.ext_go fun l => (hC hc w hw c cell l).1
  rw [FlockComplete.commit0Cut_leaf0 Claims.ZKMal.Masked.hsE _ _ (src := srcZk s t z c w cell 0) rfl]
  have hf : (fun cm : FlockComplete.Commit => { cm with
      rows := (Array.range (2 ^ (z.sch.levels.getD 0 default).d)).map (srcZk s t z c w cell 0).row0
      salts := (Array.range (2 ^ (z.sch.levels.getD 0 default).d)).map (srcZk s t z c w cell 0).salt0 }) =
      fill0Z s t z c w cell ∘ FlockComplete.eraseC := rfl
  rw [hf, comp_map, e, ← comp_map]
  rfl

/-- **Repetition `r`'s pads commitment from the source** is the honest one with the source's columns and salts
(`padsTreeCut_leaf`, `SrcCommitZ`). -/
theorem padsTreeCut_fillZ {z : ZkHidden.ZkTab t} (hC : SrcCommitZ s t z) (hc : CtxZ s t) {w : Claims.Flock.Wit}
    (hw : Traced t w) (c : Message × Live s) (cell : Claims.ZKMal.Masked.ExeCell) (r : Fin 2) :
    FlockComplete.padsTreeCut Claims.ZKMal.Masked.hsE (padsNZ t z) ((srcZk s t z c w cell 0).rep r.val) =
      fillPZ s t z c w cell r.val <$> FlockComplete.innerCommitP Claims.ZKMal.Masked.hsE (padsZ t z cell r.val)
        ((maskTape cell).innerSalt 0 r.val) := by
  have e := FlockComplete.ext_go fun l => (hC hc w hw c cell l).2 r
  rw [FlockComplete.padsTreeCut_leaf Claims.ZKMal.Masked.hsE _ (src := (srcZk s t z c w cell 0).rep r.val) rfl]
  have hf : (fun ic : FlockComplete.InnerCommit => { ic with
      ch := (Array.range (padsNZ t z)).map ((srcZk s t z c w cell 0).rep r.val).ch
      cm := (Array.range (padsNZ t z)).map ((srcZk s t z c w cell 0).rep r.val).cm
      salts := (Array.range (padsNZ t z)).map ((srcZk s t z c w cell 0).rep r.val).padSalt }) =
      fillPZ s t z c w cell r.val ∘ FlockComplete.eraseIC := rfl
  rw [hf, comp_map, e, ← comp_map]
  rfl

/-- **The source's commitments erase to the honest ones** (`SrcCommitZ` at `commit0Cut_fillZ`, `padsTreeCut_fillZ`), at
the honest level-0 commitment `cm0` and repetition `r`'s pads commitment `ic`. -/
theorem erase_fillZ {z : ZkHidden.ZkTab t} (hc : CtxZ s t) {w : Claims.Flock.Wit} (hw : Traced t w)
    (c : Message × Live s) (cell : Claims.ZKMal.Masked.ExeCell) {r : ℕ} (hr : r < 2) {cm0 : FlockComplete.Commit}
    {ic : FlockComplete.InnerCommit}
    (hcm : FlockComplete.commitPZk Claims.ZKMal.Masked.hsV (stZ t).merkle (z.sch.levels.getD 0 default) z.tPad
      (FlockComplete.packed (trZ t w cell) (stZ t).m) ((maskTape cell).extra 0) ((maskTape cell).lanePad 0)
      ((maskTape cell).salt 0 0 0) = .ok cm0)
    (hic : FlockComplete.innerCommitP Claims.ZKMal.Masked.hsV (padsZ t z cell r) ((maskTape cell).innerSalt 0 r) =
      .ok ic) :
    FlockComplete.eraseC (fill0Z s t z c w cell cm0) = FlockComplete.eraseC cm0 ∧
      FlockComplete.eraseIC (fillPZ s t z c w cell r ic) = FlockComplete.eraseIC ic := by
  have h1 := (srcCommitZ z hc w hw c cell #[]).1
  rw [commit0Cut_fillZ (srcCommitZ z) hc hw c cell, Functor.map_map, Claims.ZKMal.Masked.go_map,
    Claims.ZKMal.Masked.go_map, Claims.ZKMal.Masked.commitPZk_quiet _ _ _ _ _ _ _ #[], hcm] at h1
  have h2 := (srcCommitZ z hc w hw c cell #[]).2 ⟨r, hr⟩
  rw [padsTreeCut_fillZ (srcCommitZ z) hc hw c cell ⟨r, hr⟩, Functor.map_map, Claims.ZKMal.Masked.go_map,
    Claims.ZKMal.Masked.go_map, FlockComplete.innerCommitP_quiet _ _ _ #[], hic] at h2
  simp only [Except.map, Prod.mk.injEq, Except.ok.injEq] at h1 h2
  exact ⟨h1.1, h2.1⟩

/-! ## The session -/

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

/-- **Two runs bound after two runs in step send the same bodies, and under `E` return the same value or neither
returns**, where the continuations do. -/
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

/-- **The two sessions walked together** (`AssembleZ`, `WalkZ`; the deployed `simSession_of` and `simFin_of` at our
table): the schedules, the commitments from the source's leaves (`SrcCommitZ`: the honest ones with the source's rows,
salts and columns, `fill0Z`, `fillPZ`), the link, and each repetition from its first round, repetition `1`'s prior
points repetition `0`'s. Where each repetition read from the source sends the honest one's bodies and returns its
transcript, and under `E` its proof, the reading's session sends the honest session's bodies, and under `E` returns
what it returns. -/
theorem sessionBothZ {z : ZkHidden.ZkTab t} (hC : SrcCommitZ s t z) (hc : CtxZ s t) {w : Claims.Flock.Wit}
    (hw : Traced t w) (c : Message × Live s) (cell : Claims.ZKMal.Masked.ExeCell) (n : ℕ) (E : Prop)
    (hrep : ∀ k < 2, ∀ (dom : ByteArray) (cm : FlockComplete.Commit) (ic : FlockComplete.InnerCommit)
      (extras : Array _root_.Flock.Claim) (l : Array Hash.Msg),
      FlockComplete.commitPZk Claims.ZKMal.Masked.hsV (stZ t).merkle (z.sch.levels.getD 0 default) z.tPad
          (FlockComplete.packed (trZ t w cell) (stZ t).m) ((maskTape cell).extra 0) ((maskTape cell).lanePad 0)
          ((maskTape cell).salt 0 0 0) = .ok cm →
      FlockComplete.innerCommitP Claims.ZKMal.Masked.hsV (padsZ t z cell k) ((maskTape cell).innerSalt 0 k) =
        .ok ic →
      (stZ t).extra (ptsLZ s c.2) = .ok extras → l.size = repAt s k →
      Both (fun a b _ => a.2 = b.2 ∧ (E → a.1 = b.1))
        (((FlockComplete.repCut (FlockComplete.asksCut (liveCoin s c.2) n) Claims.ZKMal.Masked.hsE (stZ t) z.sch k
          dom (fill0Z s t z c w cell cm) extras (fillPZ s t z c w cell k ic) ((srcZk s t z c w cell 0).rep k)
          (priorZ s t c.2 k) (FlockComplete.MaskRank.masksOf #[t])[0]!).run
          (_root_.Flock.Transcript.init #[] dom)).go l)
        (((FlockComplete.repPZk (FlockComplete.asksCut (liveCoin s c.2) n) Claims.ZKMal.Masked.hsE (stZ t) z.sch
          z.tPad k dom (trZ t w cell) (FlockComplete.packed (trZ t w cell) (stZ t).m) cm extras (padsZ t z cell k) ic
          ((maskTape cell).extra 0) ((maskTape cell).lanePad 0) ((maskTape cell).salt 0 k)
          ((maskTape cell).nonce 0 k) (priorZ s t c.2 k) (FlockComplete.MaskRank.masksOf #[t])[0]!).run
          (_root_.Flock.Transcript.init #[] dom)).go l)) :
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
    exact congrArg (fun x => x.go l) (commit0Cut_fillZ hC hc hw c cell)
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
  have hcmV : FlockComplete.commitPZk Claims.ZKMal.Masked.hsV (stZ t).merkle (z.sch.levels.getD 0 default) z.tPad
      (FlockComplete.packed (trZ t w cell) (stZ t).m) ((maskTape cell).extra 0) ((maskTape cell).lanePad 0)
      ((maskTape cell).salt 0 0 0) = .ok cmsP[0]! := by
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
      (congrArg (fun x => x.go l) (padsTreeCut_fillZ hC hc hw c cell ⟨k, hk'⟩)))) ?_
    rintro icC icP l2 ⟨rfl, e2⟩
    have hl2 := (Still.go (Still.of_pureS (innerCommitP_pureS _ _ _)) e2).symm
    subst hl2
    have hicV : FlockComplete.innerCommitP Claims.ZKMal.Masked.hsV (padsZ t z cell k) ((maskTape cell).innerSalt 0 k) =
        .ok icP := Ret.of_pureS (innerCommitP_pureS _ _ _) (fun _ h => h) _ _ _ e2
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

/-- **`SessionZ` from the source parts** (`AssembleZ`; the deployed `simSession_of` at our table): the walk
(`sessionBothZ`) with each repetition from its first round (`repZ_nf`) at the source's commitments, which erase to the
honest ones (`erase_fillZ`). -/
theorem sessionZ_of {z : ZkHidden.ZkTab t} (hC : SrcCommitZ s t z) (hP : SrcPiopZ s t z) (hL : SrcLigZ s t z)
    (hI : SrcInnerZ s t z) : SessionZ s t z := by
  intro hc w hw c cell n hn
  refine (sessionBothZ hC hc hw c cell n False fun k hk dom cm ic extras l hcm hic hex hl => ?_).1
  obtain ⟨h1, h2⟩ := erase_fillZ hc hw c cell hk hcm hic
  exact both_mono (both_of_nf (repZ_nf hP hL hI hc hw c cell hn ⟨k, hk⟩ dom h1 h2 hex l hl))
    fun _ _ _ h => ⟨h.1, False.elim⟩

/-- **`AssembleZ`** (`sessionZ_of`). -/
theorem assembleZ (z : ZkHidden.ZkTab t) : AssembleZ s t z :=
  fun hC hP hL hI => sessionZ_of hC hP hL hI

/-- **`SessionZ` from the three source parts**, the commitments' part proved (`srcCommitZ`). -/
theorem sessionZ_of_sources (z : ZkHidden.ZkTab t) (hP : SrcPiopZ s t z) (hL : SrcLigZ s t z)
    (hI : SrcInnerZ s t z) : SessionZ s t z :=
  sessionZ_of (srcCommitZ z) hP hL hI

end Session

end FlockArgument.Masked
