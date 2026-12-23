import Proofs.Flock.Argument.Masked.Sources.Piop

/-!
# `SrcLigZ`: level 0's opening's values in the source at our table

`SrcLigZ` (`Masked/Point.lean`) is the deployed `Claims.ZKMal.Masked.LigSrcE` at one `ZkTab` of `t`, Core's coins and
the window's cell. As there (`ligSrcE_of`), the honest PIOP answered by `asksCut` returns as it does at Core's answers
(`LigLock.piopPZk_cut_ok`), so it sent `piopZk` bodies from `repAt s r`, landing at `p0Z` (`piopPZk_exact`), and
returned the closed form's switched vectors (`swsZ`); what is left is `LigHyp` there (`LigHypZ`), from the schedule's
facts and six value statements at our table (`ligHypZ_of`; the deployed `ligHypE_of`): `LigOodZ`, `LigMsgZ`,
`LigSumsZ`, `LigY1Z`, `LigYbarZ`, `LigSaltZ`, the deployed `LigOodE` … `LigSaltE` at our table, whose deployed proofs
(`ligOodE` … `ligSaltE`) read the same x-free model facts as `srcPiopZ`'s (`srcZk_masked_pad`, `trZ_bits`,
`passesZ_of` for the guarded `y₁'` and salts).
-/

set_option autoImplicit false

namespace FlockArgument.Masked

open Verity Verity.Flock Verity.Flock.Argument FlockArgument FlockDeploy
open FlockSoundness FlockSoundness.Discharge FlockSoundness.Discharge.Composed FlockSoundness.Discharge.ZkEveryCoin
open FlockSoundness.Refine FlockSoundness.Model FlockSoundness.Discharge.ZkSession
open Rounds (Message History)

local notation "𝔽" => FlockLevel3.GF128

set_option synthInstance.maxSize 100000
set_option synthInstance.maxHeartbeats 1000000 -- instance search over the view's and the randomness's product types

variable {s : Setting} {t : _root_.Flock.Stmt}

/-- Repetition `r`'s round after its PIOP, Ligerito's first. -/
def p0Z (s : Setting) (t : _root_.Flock.Stmt) (r : ℕ) : ℕ := repAt s r + FlockComplete.piopRoundsZk s.spec t

/-- **Repetition `r`'s switched vectors at Core's answers**: the honest ring switch's, in closed form from its first
round (`piopPZk_exact`; the deployed `swsE`). -/
noncomputable def swsZ (s : Setting) (t : _root_.Flock.Stmt) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) (r : ℕ) (extras : Array _root_.Flock.Claim) : Array _root_.Flock.Switched :=
  FlockComplete.Replay.Rs.sws (_root_.Flock.abcClaims (stZ t).m (stZ t).kLog
      (FlockComplete.Replay.Zc.out (stZ t).m (FlockComplete.Replay.Zc.coinsAt (liveAnswers s c.2) (repAt s r))
        (trZ t w cell))
      (FlockComplete.Replay.Lc.out (stZ t).fold (stZ t).m (trZ t w cell)
        (FlockComplete.Replay.Zc.out (stZ t).m (FlockComplete.Replay.Zc.coinsAt (liveAnswers s c.2) (repAt s r))
          (trZ t w cell))
        (FlockComplete.Replay.Lc.coinsAt (liveAnswers s c.2) (repAt s r + 3 + ((stZ t).m - 6))
          ((stZ t).fold.kLog - 6))) ++ extras)
    (FlockComplete.Replay.Rs.coinsAt (liveAnswers s c.2)
      (repAt s r + 3 + ((stZ t).m - 6) + 3 + ((stZ t).fold.kLog - 6)) (2 + extras.size))

/-- **A statement of each repetition at our table**: at the setting, a witness satisfying `t`, Core's coins with no
refusal seen before round `n`, the cell, repetition `r` and the table's extra claims at the link's points (the deployed
`LigEach`). -/
def LigEachZ (s : Setting) (t : _root_.Flock.Stmt)
    (P : Claims.Flock.Wit → (Message × Live s) → Claims.ZKMal.Masked.ExeCell → ℕ → Fin 2 →
      Array _root_.Flock.Claim → Prop) : Prop :=
  CtxZ s t → ∀ w, Traced t w → ∀ (c : Message × Live s) (cell : Claims.ZKMal.Masked.ExeCell) (n : ℕ),
    ¬ RefBeforeZ s t c.2 n → ∀ (r : Fin 2) (extras : Array _root_.Flock.Claim),
      (stZ t).extra (ptsLZ s c.2) = .ok extras → P w c cell n r extras

/-- Repetition `r`'s basis at Core's coins: its switched vectors' (`swsZ`). -/
noncomputable abbrev basisZ (s : Setting) (t : _root_.Flock.Stmt) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) (r : Fin 2) (extras : Array _root_.Flock.Claim) : Array _root_.Flock.F128 :=
  FlockComplete.basisVals (swsZ s t c w cell r.val extras) ((stZ t).m - 7)

/-- The one table's packed table, at the honest trace. -/
noncomputable abbrev tabLZ (t : _root_.Flock.Stmt) (w : Claims.Flock.Wit) (cell : Claims.ZKMal.Masked.ExeCell) :
    Array _root_.Flock.F128 :=
  FlockComplete.packed (trZ t w cell) (stZ t).m

/-- Repetition `r`'s source. -/
noncomputable abbrev srcLZ (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) (c : Message × Live s)
    (w : Claims.Flock.Wit) (cell : Claims.ZKMal.Masked.ExeCell) (r : Fin 2) : FlockComplete.RepSrc :=
  (srcZk s t z c w cell 0).rep r.val

/-- **What the source carries for level 0's opening, at Core's coins** (the deployed `LigHypE`): repetition `r`'s source
holds what the honest opening computes at Core's coins from round `p0Z` on, with the basis of the PIOP's switched
vectors there. -/
def LigHypZ (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) : Prop := LigEachZ s t fun w c cell n r extras =>
  FlockComplete.LigLock.LigHyp (liveCoin s c.2) n (p0Z s t r.val) (stZ t).merkle z.sch (tabLZ t w cell)
    (basisZ s t c w cell r extras) (layZ t z) (padsZ t z cell r.val).h r.val z.tPad ((maskTape cell).extra 0)
    ((maskTape cell).lanePad 0) ((maskTape cell).salt 0 r.val) (srcLZ s t z c w cell r)

/-- **`SrcLigZ` from the source at Core's coins** (`LigHypZ`; the deployed `ligSrcE_of`): the honest PIOP answered by
`asksCut` returns as it does at Core's answers (`piopPZk_cut_ok`), so it sent `piopZk` bodies from `repAt s r`, landing
at `p0Z`, and returned `swsZ` (`piopPZk_exact`). -/
theorem srcLigZ_of {z : ZkHidden.ZkTab t} (h : LigHypZ s t z) : SrcLigZ s t z := by
  intro hc w hw c cell n hn r dom cm0 ic extras he l hl zp lp ss T sws t' l' hp
  have hr : ∀ k < n, FlockComplete.coinOf (liveAnswers s c.2 k) = liveCoin s c.2 k := fun _ _ => rfl
  have hp' := FlockComplete.LigLock.piopPZk_cut_ok _ n (liveAnswers s c.2) hr _ _ _ _ _ _ _ _ _ hp
  obtain ⟨h25, -⟩ := FlockSoundness.Discharge.ZkHidden.schedule_range z.hz
  have hk6 : 6 ≤ t.c.kLog := z.wf.1.hk6
  have hm : 14 ≤ (stZ t).m := by rw [stZ_eq]; show 14 ≤ t.m; omega
  obtain ⟨hsize, hsws⟩ := FlockComplete.LigLock.piopPZk_exact _ _ hm _ _ _ _ _ _ _ _ hp'
  obtain ⟨p, sample, hfit, hT, hcnt, hs⟩ := hc
  have hspec : s.spec = t.spec := (masked_setupHidden hT hcnt hs).2.1
  have hex : extras.size = t.regions.size * s.spec.points := by
    rw [stZ_eq] at he
    rw [FlockComplete.JsonRT.extraClaims_size he]
    simp [ptsLZ]
  have hslot : l'.size = p0Z s t r.val := by
    rw [hsize, hl, p0Z, stZ_eq]
    unfold FlockComplete.piopZk FlockComplete.piopRoundsZk
    rw [hex]
    show _ + (3 + (t.m - 6) + (3 + (t.c.kLog - 6)) + (3 + t.regions.size * s.spec.points)) =
      _ + (t.m + t.c.kLog - 6 + (2 + s.spec.points * t.regions.size + 1))
    rw [Nat.mul_comm s.spec.points]
    omega
  rw [hl] at hsws
  rw [hslot, show sws = swsZ s t c w cell r.val extras from hsws]
  exact h ⟨p, sample, hfit, hT, hcnt, hs⟩ w hw c cell n hn r extras he

/-! ## The six values at our table

Each is the deployed field statement (`LigOodE` … `LigSaltE`, `Claims/ZK/SimLig.lean`) at our table, Core's coins
(`liveCoin`, from `p0Z`) and the cell (`maskTape`). Open: each is to be proved as the deployed `ligOodE`, `ligMsgE`,
`ligSumsE`, `ligY1E`, `ligYbarE`, `ligSaltE` are, at our objects: the source's masked values below `h_ab` are
`Composed.honestAt` plus the honest pads (`srcZk_masked_pad`, under `ReadPadsZ`), the view's table is the honest
trace's (`trZ_bits`, under `ReadMaskZ`), its extra lanes, lane pads and levels ≥ 1's salts are the cell's (a fact about
the cell's reading, risk R2, still to be stated), and the guarded `y₁'` and salts are sent where the restart's check is
seen (`passesZ_of`). -/

section Fields

open FlockComplete FlockComplete.LigLock

/-- **Level 0's out-of-domain value at Core's coins** (the deployed `LigOodE`). -/
def LigOodZ (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) : Prop := LigEachZ s t fun w c cell _ r _ =>
  (srcLZ s t z c w cell r).masked ((layZ t z).lgOod 0) =
    mleF (tabLZ t w cell) (zS (liveCoin s c.2) (p0Z s t r.val) z.sch.n) + (padsZ t z cell r.val).h[(layZ t z).lgOod 0]!

/-- **Level 0's lane messages at Core's coins** (the deployed `LigMsgE`). -/
def LigMsgZ (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) : Prop :=
  LigEachZ s t fun w c cell _ r extras =>
  ∀ i < z.sch.k0, mmOf (srcLZ s t z c w cell r) (layZ t z) i =
    maskMsg (layZ t z) (padsZ t z cell r.val).h i
      (roundPoly (tabS (liveCoin s c.2) (p0Z s t r.val) (tabLZ t w cell) i)
        (wS (liveCoin s c.2) (p0Z s t r.val) (basisZ s t c w cell r extras) z.sch.n i))

/-- **Level 0's pair's sums at Core's coins** (the deployed `LigSumsE`). -/
def LigSumsZ (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) : Prop :=
  LigEachZ s t fun w c cell _ r extras =>
  let src := srcLZ s t z c w cell r
  let lay := layZ t z
  let h := (padsZ t z cell r.val).h
  let wk := wS (liveCoin s c.2) (p0Z s t r.val) (basisZ s t c w cell r extras) z.sch.n z.sch.k0
  let N := (tabS (liveCoin s c.2) (p0Z s t r.val) (tabLZ t w cell) z.sch.k0).size
  (⟨src.masked (lay.lgE 0 0), src.masked (lay.lgE 0 1)⟩ : _root_.Flock.F256) =
      dotK wk (embedF ((Array.range N).map ((maskTape cell).extra 0 (2 * r.val)))) + ⟨h[lay.lgE 0 0]!, h[lay.lgE 0 1]!⟩ ∧
    (⟨src.masked (lay.lgE 1 0), src.masked (lay.lgE 1 1)⟩ : _root_.Flock.F256) =
      dotK wk (embedF ((Array.range N).map ((maskTape cell).extra 0 (2 * r.val + 1)))) +
        ⟨h[lay.lgE 1 0]!, h[lay.lgE 1 1]!⟩

/-- **The restart's `y₁'` at Core's coins** (the deployed `LigY1E`): where the pair's coins are answered and
independent. -/
def LigY1Z (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) : Prop := LigEachZ s t fun w c cell n r _ =>
  let tk := tabS (liveCoin s c.2) (p0Z s t r.val) (tabLZ t w cell) z.sch.k0
  let ρ := rhoS (liveCoin s c.2) (p0Z s t r.val) z.sch.k0
  p0Z s t r.val + 3 + z.sch.k0 < n → _root_.Flock.Zk.rhoIndependent ρ = true →
    (srcLZ s t z c w cell r).y1 = (Array.range tk.size).map fun i =>
      tk[i]! + ρ.1.smul ((Array.range tk.size).map ((maskTape cell).extra 0 (2 * r.val)))[i]! +
        ρ.2.smul ((Array.range tk.size).map ((maskTape cell).extra 0 (2 * r.val + 1)))[i]!

/-- **The restart's `ȳ` at Core's coins** (the deployed `LigYbarE`). -/
def LigYbarZ (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) : Prop := LigEachZ s t fun w c cell n r _ =>
  let ρ := rhoS (liveCoin s c.2) (p0Z s t r.val) z.sch.k0
  let lp := (maskTape cell).lanePad 0
  let L := 2 ^ (z.sch.levels.getD 0 default).lanes
  p0Z s t r.val + 3 + z.sch.k0 < n → _root_.Flock.Zk.rhoIndependent ρ = true →
    (srcLZ s t z c w cell r).ybar = (Array.range z.tPad).map fun i =>
      (List.range L).foldl
        (fun acc l => acc +
          ((_root_.Flock.eqTableK ((Array.range z.sch.k0).map (chS (liveCoin s c.2) (p0Z s t r.val))))[l]!).smul
            (lp l i))
        (ρ.1.smul (lp (L + 2 * r.val) i) + ρ.2.smul (lp (L + 2 * r.val + 1) i))

/-- **Levels ≥ 1's salts at Core's coins** (the deployed `LigSaltE`). -/
def LigSaltZ (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) : Prop := LigEachZ s t fun w c cell n r _ =>
  p0Z s t r.val + 3 + z.sch.k0 < n →
    _root_.Flock.Zk.rhoIndependent (rhoS (liveCoin s c.2) (p0Z s t r.val) z.sch.k0) = true →
    ∀ i, 1 ≤ i → i < z.sch.levels.size → ∀ q < 2 ^ (z.sch.levels.getD i default).d,
      fitBytes (stZ t).merkle.saltBytes ((srcLZ s t z c w cell r).hiSalt i q) =
        fitBytes (stZ t).merkle.saltBytes ((maskTape cell).salt 0 r.val i q)

end Fields

/-- **`LigHypZ` from its fields** (the deployed `ligHypE_of`): the schedule's facts (`zk_schedule_seams`: `k₀ ≥ 1`,
`n = m − 7` with `m ≥ 25`, at least two levels) and the six values at Core's coins. -/
theorem ligHypZ_of {z : ZkHidden.ZkTab t} (hood : LigOodZ s t z) (hmsg : LigMsgZ s t z) (hsum : LigSumsZ s t z)
    (hy1 : LigY1Z s t z) (hybar : LigYbarZ s t z) (hsalt : LigSaltZ s t z) : LigHypZ s t z := by
  intro hc w hw c cell n hn r extras he
  obtain ⟨h25, -, hsm, hk0, -, hdim, -⟩ := FlockSoundness.Discharge.ZkExec.zk_schedule_seams _ _ _ _ z.hz
  obtain ⟨hn7, h2, -⟩ := hdim
  exact
    { k0 := hk0
      n0 := by omega
      levels := h2
      ood := hood hc w hw c cell n hn r extras he
      msg := hmsg hc w hw c cell n hn r extras he
      e0 := (hsum hc w hw c cell n hn r extras he).1
      e1 := (hsum hc w hw c cell n hn r extras he).2
      y1 := hy1 hc w hw c cell n hn r extras he
      ybar := hybar hc w hw c cell n hn r extras he
      salt := hsalt hc w hw c cell n hn r extras he }

/-- **`SrcLigZ` from the six values at Core's coins** (the deployed `ligSrcE_of ∘ ligHypE_of`). -/
theorem srcLigZ_of_fields {z : ZkHidden.ZkTab t} (hood : LigOodZ s t z) (hmsg : LigMsgZ s t z)
    (hsum : LigSumsZ s t z) (hy1 : LigY1Z s t z) (hybar : LigYbarZ s t z) (hsalt : LigSaltZ s t z) :
    SrcLigZ s t z :=
  srcLigZ_of (ligHypZ_of hood hmsg hsum hy1 hybar hsalt)

end FlockArgument.Masked
