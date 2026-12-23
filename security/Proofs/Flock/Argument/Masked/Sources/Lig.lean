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
`passesZ_of` for the guarded `y₁'` and salts). Proved here: `ligOodZ`, `ligYbarZ`, `ligY1Z`, `ligSaltZ`; `ligMsgZ`,
`ligSumsZ` and `srcLigZ` are `Sources/Lig/Lane.lean`'s.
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
  have hm : 14 ≤ (stZ t).m := by rw [stZ_setup]; show 14 ≤ t.m; omega
  obtain ⟨hsize, hsws⟩ := FlockComplete.LigLock.piopPZk_exact _ _ hm _ _ _ _ _ _ _ _ hp'
  obtain ⟨p, sample, hfit, hT, hcnt, hs⟩ := hc
  have hspec : s.spec = t.spec := (masked_setupHidden hT hcnt hs).2.1
  have hex : extras.size = t.regions.size * s.spec.points := by
    rw [stZ_setup] at he
    rw [FlockComplete.JsonRT.extraClaims_size he]
    simp [ptsLZ]
  have hslot : l'.size = p0Z s t r.val := by
    rw [hsize, hl, p0Z, stZ_setup]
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
(`liveCoin`, from `p0Z`) and the cell (`maskTape`), proved below as the deployed `ligOodE` … `ligSaltE` are: the
source's masked values below `h_ab` are `Composed.honestAt` plus the honest pads (`srcZk_masked_pad`), the view's table
is the honest trace's (`zwZ_trace`), its extra lanes and lane paddings are the cell's (`lanes_cellZ`), the guarded
`y₁'` and salts are sent where the restart's check is seen (`restartZ_of`), and levels ≥ 1's salts are the cell's
(`saltHi_readZ`). `LigMsgZ` and `LigSumsZ`, which read the opening's basis, are `Sources/Lig/Lane.lean`'s. -/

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

/-! ## Copies of private deployed lemmas

`Claims/ZK/SimLig.lean` keeps these private, so they are restated here, each at its deployed statement. -/

section Copies

/-- An equation in the field read as one between its values (the deployed `val_eq_of`). -/
theorem val_eq_ofZ {a : FlockLevel3.GF128} {b : _root_.Flock.F128} (h : a = FlockLevel3.GF128.of b) :
    FlockLevel3.GF128.val a = b := by
  rw [h]
  rfl

/-- `eqAt` at points of equal dimension and coordinates (the deployed `eqAt_congr_fin`). -/
theorem eqAt_congr_finZ {a b : ℕ} (h : a = b) (p : Fin a → FlockLevel3.GF128) (q : Fin b → FlockLevel3.GF128)
    (hpq : ∀ i (ha : i < a) (hb : i < b), p ⟨i, ha⟩ = q ⟨i, hb⟩) (y : ℕ) :
    FlockSoundness.Model.eqAt p y = FlockLevel3.eqAt q y := by
  subst h
  have : p = q := funext fun i => hpq i.val i.isLt i.isLt
  subst this
  rfl

/-- An equation in the extension field read as one between its values (the deployed `kVal_eq_of`). -/
theorem kVal_eq_ofZ {a : FlockLevel3.GF256} {b : _root_.Flock.F256} (h : a = FlockSoundness.Refine.gOf b) :
    Claims.ZKMal.Masked.kVal a = b := by
  rw [h]
  rfl

/-- A fold of scaled additions read in the field (the deployed `gOf_foldl_smul`). -/
theorem gOf_foldl_smulZ (E : Array _root_.Flock.F256) (lp : ℕ → _root_.Flock.F128) :
    ∀ (L : List ℕ) (a : _root_.Flock.F256),
      FlockSoundness.Refine.gOf (L.foldl (fun acc l => acc + (E[l]!).smul (lp l)) a) =
        FlockSoundness.Refine.gOf a + (L.map fun l =>
          FlockSoundness.Refine.gOf E[l]! * FlockLevel3.embed (FlockSoundness.Refine.fOf (lp l))).sum
  | [], a => by simp
  | l :: L, a => by
    rw [List.foldl_cons, gOf_foldl_smulZ E lp L, FlockSoundness.Refine.gOf_add, FlockSoundness.Refine.gOf_smul,
      List.map_cons, List.sum_cons, add_assoc]

/-- Fitting a salt to 192 bytes after `fit192` is fitting it (the deployed `fitBytes_fit192`). -/
theorem fitBytes_fit192Z (b : ByteArray) :
    FlockComplete.fitBytes 192 (Claims.ZKMal.Masked.fit192 b) = FlockComplete.fitBytes 192 b := by
  rw [Claims.ZKMal.Masked.fitBytes_of_size (Claims.ZKMal.Masked.LigPf.fit192_size b)]
  unfold Claims.ZKMal.Masked.fit192 FlockComplete.fitBytes
  rw [show 192 - min 192 b.size = 192 - b.size by omega]

/-- Past its first coordinate, entry `i` of a point is entry `i + 1` (the deployed `extract_one_get`). -/
theorem extract_one_getZ (a : Array _root_.Flock.F128) {i : ℕ} (hi : i + 1 < a.size) :
    (a.extract 1 a.size)[i]! = a[i + 1]! := by
  rw [getElem!_pos _ i (by rw [Array.size_extract]; omega), Array.getElem_extract,
    ← getElem!_pos a (1 + i) (by omega), Nat.add_comm]

/-- `eqAt` at points of equal dimension and coordinates (the deployed `eqAt_congr_fin'`). -/
theorem eqAt_congr_finZ' {a b : ℕ} (h : a = b) (p : Fin a → FlockLevel3.GF128) (q : Fin b → FlockLevel3.GF128)
    (hpq : ∀ i (ha : i < a) (hb : i < b), p ⟨i, ha⟩ = q ⟨i, hb⟩) (y : ℕ) :
    FlockSoundness.Model.eqAt p y = FlockSoundness.Model.eqAt q y := by
  subst h
  have : p = q := funext fun i => hpq i.val i.isLt i.isLt
  subst this
  rfl

/-- **Folds that agree on their entries** (the deployed `fold_gv`): tables folded by `foldLo` at `t i` and arrays folded
by `foldK` at `ch i`, equal on the first `2^M` entries and at each of the first `k ≤ M` challenges, agree on the first
`2^(M − i)` entries after `i ≤ k` folds. -/
theorem fold_gvZ {M k : ℕ} (hk : k ≤ M) (u : ℕ → ℕ → FlockLevel3.GF256) (a : ℕ → Array _root_.Flock.F256)
    (t : ℕ → FlockLevel3.GF256) (ch : ℕ → _root_.Flock.F256)
    (hu : ∀ i, u (i + 1) = FlockSoundness.foldLo (t i) (u i)) (ha : ∀ i, a (i + 1) = FlockComplete.foldK (ch i) (a i))
    (ht : ∀ i < k, t i = FlockSoundness.Refine.gOf (ch i)) (hsz : (a 0).size = 2 ^ M)
    (h0 : ∀ y < 2 ^ M, u 0 y = FlockComplete.Replay.Lg.gv (a 0) y) :
    ∀ i ≤ k, (a i).size = 2 ^ (M - i) ∧ ∀ y < 2 ^ (M - i), u i y = FlockComplete.Replay.Lg.gv (a i) y := by
  intro i
  induction i with
  | zero =>
    intro _
    rw [Nat.sub_zero]
    exact ⟨hsz, h0⟩
  | succ i ih =>
    intro hi
    obtain ⟨hs, hu'⟩ := ih (by omega)
    have hp : 2 ^ (M - i) = 2 * 2 ^ (M - (i + 1)) := by
      rw [← pow_succ']
      congr 1
      omega
    refine ⟨by rw [ha, FlockComplete.Replay.Lg.foldK_size, hs, hp]; omega, fun y hy => ?_⟩
    rw [hu, ha, FlockComplete.Replay.Lg.gv_foldK _ _ (by rw [hs, hp]; omega), ← ht i (by omega)]
    unfold FlockSoundness.foldLo
    rw [hu' (2 * y) (by omega), hu' (2 * y + 1) (by omega)]

/-- **Two limbs read as one element** (the deployed `mk_val_eq`): where the model's element of limbs `a`, `b` is `R`'s,
`R` is the pair of the limbs' values. -/
theorem mk_val_eqZ {a b : FlockLevel3.GF128} {R : _root_.Flock.F256}
    (h : FlockSoundness.execArith.ofLimbs a b = FlockSoundness.Refine.gOf R) :
    (⟨FlockLevel3.GF128.val a, FlockLevel3.GF128.val b⟩ : _root_.Flock.F256) = R := by
  have e : FlockLevel3.GF256.of ⟨FlockLevel3.GF128.val a, FlockLevel3.GF128.val b⟩ = FlockSoundness.Refine.gOf R := by
    rw [FlockLevel3.ofLimbs, ← h, FlockSoundness.Discharge.ZkExec.ofLimbs_eq]
    rfl
  exact congrArg Claims.ZKMal.Masked.kVal e

end Copies

/-! ## The coins after the PIOP -/

/-- **Element `e` of repetition `q`'s round `f` after its PIOP** is Core's coin at round `p0Z s t q + f sch`. -/
theorem ligCoin_p0Z (z : ZkHidden.ZkTab t) (ω : Live s) (q : ℕ) (f : _root_.Flock.Schedule → ℕ) (e : ℕ) :
    ligCoin s t ω q f e = liveCoin s ω (p0Z s t q + f z.sch) e := by
  unfold ligCoin repCoin ligOff p0Z
  rw [z.hz]
  simp only [Nat.add_assoc]

/-- **Level 0's out-of-domain point's `eq` at Core's coins** is the executable's `eq` table at the reply to round
`p0Z` (the deployed `eqAt_oodPoint`). -/
theorem eqAt_oodPointZ (z : ZkHidden.ZkTab t) (c : Message × Live s) (r : Fin 2) {y : ℕ}
    (hy : y < 2 ^ (z.table.S.m - 7)) :
    FlockSoundness.Model.eqAt (Composed.oodPoint z.table t (czZk s t z.table c) r 0) y =
      FlockLevel3.GF128.of (_root_.Flock.eqTable (FlockComplete.LigLock.zS (liveCoin s c.2) (p0Z s t r.val)
        z.sch.n))[y]! := by
  obtain ⟨h25, -, hsm, -, -, hdim, -⟩ := FlockSoundness.Discharge.ZkExec.zk_schedule_seams _ _ _ _ z.hz
  obtain ⟨hn7, -⟩ := hdim
  have hm : z.table.S.m = t.m := rfl
  have h0 : 0 < (Composed.layOf z.table t).nOod0 := by
    rw [← layZ_eq]
    simp [layZ, _root_.Flock.Zk.PadLayout.new]
  have hzs : (FlockComplete.LigLock.zS (liveCoin s c.2) (p0Z s t r.val) z.sch.n).size = z.table.S.m - 7 := by
    simp [FlockComplete.LigLock.zS]
    omega
  rw [FlockLevel3.eqTable_eqAt _ _ (by rw [hzs]; exact hy)]
  refine eqAt_congr_finZ hzs.symm _ _ (fun i ha hb => ?_) y
  unfold Composed.oodPoint
  rw [dite_eq_left ⟨h0, by omega⟩]
  have hi : i < z.sch.n := by omega
  unfold FlockComplete.LigLock.zS
  rw [getElem!_pos _ i (by simpa using hi), Array.getElem_map, Array.getElem_range]
  show FlockSoundness.Refine.fOf (ligCoin s t c.2 r.val (fun _ => 0) i) = _
  rw [ligCoin_p0Z z]
  rfl

/-! ## `LigOodZ` -/

/-- **Level 0's out-of-domain value at Core's coins**: the source's masked value there is the packed honest trace's
multilinear extension at `zS`, plus its pad (the deployed `ligOodE`). -/
theorem ligOodZ (z : ZkHidden.ZkTab t) : LigOodZ s t z := by
  intro hc w hw c cell n hn r extras he
  obtain ⟨h25, h35, hsm, hk0, -, hdim, -⟩ := FlockSoundness.Discharge.ZkExec.zk_schedule_seams _ _ _ _ z.hz
  obtain ⟨hn7, -⟩ := hdim
  have hm : z.table.S.m = t.m := rfl
  have hlo : Composed.layOf z.table t = layZ t z := (layZ_eq t z).symm
  have hk : (layZ t z).lgOod 0 < (layZ t z).hab := by
    rw [← hlo]
    simp only [Composed.layOf, _root_.Flock.Zk.PadLayout.new, _root_.Flock.Zk.PadLayout.lgOod,
      _root_.Flock.Zk.PadLayout.hab]
    omega
  rw [srcZk_masked_pad z c w cell r hk]
  congr 1
  have h0 : 0 < (Composed.layOf z.table t).nOod0 := by
    simp [Composed.layOf, _root_.Flock.Zk.PadLayout.new]
  have e := Composed.honestAt_lgOod z.table t (czZk s t z.table c) r (zwZ s t z c w cell)
    ((cellRandZk z c cell).1.2.1.2.1 r) 0 h0
  rw [hlo] at e
  rw [e]
  have hM7 : 7 ≤ t.m := by omega
  have hmL : (stZ t).m = t.m := by rw [stZ_setup]; rfl
  have hsz : (tabLZ t w cell).size = 2 ^ (z.table.S.m - 7) := by
    unfold tabLZ
    rw [FlockComplete.JsonRT.packed_size, hmL, hm]
  apply val_eq_ofZ
  simp only [FlockComplete.mleF]
  rw [FlockComplete.Replay.Zc.of_sumF, hsz]
  refine Finset.sum_congr rfl fun y hy => ?_
  rw [Finset.mem_range] at hy
  have hwd : Composed.wordOf (zwZ s t z c w cell) y = FlockSoundness.Refine.fOf (tabLZ t w cell)[y]! := by
    unfold tabLZ
    rw [hmL]
    exact FlockComplete.wordOf_packed _ _ (zwZ_trace z c w cell) hy hM7
  rw [eqAt_oodPointZ z c r hy]
  refine (congrArg (_ * ·) hwd).trans ?_
  exact (mul_comm _ _).trans (FlockSoundness.Refine.fOf_mul _ _).symm

/-! ## The cell's lanes and the lane coins -/

/-- **The reading's lane paddings, extra lanes and their paddings are the cell's** (`lanePads_readZ` through
`cellRandZk_eq`). -/
theorem lanes_cellZ (z : ZkHidden.ZkTab t) (c : Message × Live s) (cell : Claims.ZKMal.Masked.ExeCell) :
    (∀ (l : Fin (tabZk z.table t).z.nL) (k : Fin (tabZk z.table t).z.tpad),
      (cellRandZk z c cell).1.2.1.1 l k = fOf ((maskTape cell).lanePad 0 l.val k.val)) ∧
    (∀ (r i : Fin 2) (col : Fin (tabZk z.table t).z.L),
      (cellRandZk z c cell).1.2.1.2.1 r i col = fOf ((maskTape cell).extra 0 (2 * r.val + i.val) col.val)) ∧
    (∀ (r i : Fin 2) (k : Fin (tabZk z.table t).z.tpad),
      (cellRandZk z c cell).1.2.1.2.2 r i k =
        fOf ((maskTape cell).lanePad 0 (2 ^ (lv0Z z).lanes + (2 * r.val + i.val)) k.val)) := by
  rw [cellRandZk_eq]
  exact lanePads_readZ z cell

/-- **The model's lane challenge `q` is `chS`'s** at Core's coins from `p0Z`. -/
theorem lane_czZk (z : ZkHidden.ZkTab t) (c : Message × Live s) (r : Fin 2) (q : ℕ) (hq : q < z.table.sch.k0) :
    (czZk s t z.table c).rest.lane r ⟨q, hq⟩ = FlockComplete.LigLock.chS (liveCoin s c.2) (p0Z s t r.val) q := by
  show coreK s c.2 (repAt s r.val + ligOff s t fun _ => 2 + q) = _
  have e : repAt s r.val + ligOff s t (fun _ => 2 + q) = p0Z s t r.val + 2 + q := by
    unfold ligOff p0Z
    rw [z.hz]
    dsimp only
    omega
  rw [e]
  rfl

/-- **The model's pair `ρ` is `rhoS`'s** at Core's coins from `p0Z`. -/
theorem rho_czZk (z : ZkHidden.ZkTab t) (c : Message × Live s) (r : Fin 2) :
    (czZk s t z.table c).rho r = FlockComplete.LigLock.rhoS (liveCoin s c.2) (p0Z s t r.val) z.sch.k0 := by
  have e : repAt s r.val + (rhoOff s t).getD 0 = p0Z s t r.val + 2 + z.sch.k0 := by
    rw [rhoOff_eq (s := s) z.hz]
    unfold ligOff p0Z
    rw [z.hz]
    dsimp only [Option.getD_some]
    omega
  show (coreK s c.2 (repAt s r.val + (rhoOff s t).getD 0), coreK s c.2 (repAt s r.val + (rhoOff s t).getD 0 + 1)) = _
  rw [e, show p0Z s t r.val + 2 + z.sch.k0 + 1 = p0Z s t r.val + 3 + z.sch.k0 by omega]
  rfl

/-! ## `LigYbarZ` -/

/-- **The source's `ȳ` is the view's**, in both branches of `outExe` (`abort` keeps `ȳ`): the table's `ȳ` of the
reading's lane paddings and extra lanes' paddings. -/
theorem srcZk_ybar (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) (r : Fin 2) :
    ((srcZk s t z c w cell 0).rep r.val).ybar = Array.ofFn fun i =>
      Claims.ZKMal.Masked.kVal ((tabCZ s t z c).tab.ybar (cellRandZk z c cell).1.2.1.1
        (cellRandZk z c cell).1.2.1.2.2 r i) := by
  unfold srcZk oZk outExe
  split
  · simp only [srcOf, tabSrcViewC, ↓reduceIte, r.isLt, ↓reduceDIte, tabSrcCutC, repSrcC]
    rfl
  · simp only [srcOf, tabSrcCutC, ↓reduceIte, r.isLt, ↓reduceDIte, repSrcC]
    rfl

/-- **The table's `ȳ`**: the lane paddings under `eq(r̄)` plus the pair's coins times the extra lanes' paddings. -/
theorem tab_ybarZ (z : ZkHidden.ZkTab t) (c : Message × Live s) (r : Fin 2)
    (μ0 : Fin (tabZk z.table t).z.nL → Fin (tabZk z.table t).z.tpad → FlockLevel3.GF128)
    (μR : Fin 2 → Fin 2 → Fin (tabZk z.table t).z.tpad → FlockLevel3.GF128) (i : Fin (tabZk z.table t).z.tpad) :
    (tabCZ s t z c).tab.ybar μ0 μR r i =
      ∑ l, Composed.eqLane ((czZk s t z.table c).rest.lane r) l.val * FlockLevel3.embed (μ0 l i) +
        (FlockLevel3.GF256.of ((czZk s t z.table c).rho r).1 * FlockLevel3.embed (μR r 0 i) +
          FlockLevel3.GF256.of ((czZk s t z.table c).rho r).2 * FlockLevel3.embed (μR r 1 i)) := rfl

/-- **The restart's `ȳ` at Core's coins**: the cell's lane paddings under the lane challenges' `eq` table plus the
pair's coins times the extra lanes' paddings (the deployed `ligYbarE`). -/
theorem ligYbarZ (z : ZkHidden.ZkTab t) : LigYbarZ s t z := by
  intro hc w hw c cell n hn r extras he
  dsimp only
  intro _ _
  obtain ⟨hnL, -, htp, -, -, -⟩ := tabZ_z z
  obtain ⟨-, -, hl0, -, -, -⟩ := Claims.ZKMal.Masked.zkLevel0 z.hz
  unfold srcLZ
  rw [srcZk_ybar]
  apply Array.ext
  · simp only [Array.size_ofFn, Array.size_map, Array.size_range]
    exact htp
  · intro i h1 h2
    simp only [Array.size_map, Array.size_range] at h2
    have hi : i < (tabZk z.table t).z.tpad := by rw [htp]; exact h2
    rw [Array.getElem_ofFn, Array.getElem_map, Array.getElem_range]
    apply kVal_eq_ofZ
    refine (tab_ybarZ z c r _ _ _).trans ?_
    rw [gOf_foldl_smulZ, FlockSoundness.Refine.gOf_add, FlockSoundness.Refine.gOf_smul,
      FlockSoundness.Refine.gOf_smul, FlockLevel3.list_sum_range]
    refine (add_comm _ _).trans (congrArg₂ (· + ·) ?_ ?_)
    · have e0 := (lanes_cellZ z c cell).2.2 r 0 ⟨i, hi⟩
      have e1 := (lanes_cellZ z c cell).2.2 r 1 ⟨i, hi⟩
      simp only [Fin.val_zero, Fin.val_one, Nat.add_zero] at e0 e1
      rw [← Nat.add_assoc] at e1
      rw [rho_czZk z c r]
      exact congrArg₂ (· + ·) (congrArg₂ (· * ·) rfl (congrArg FlockLevel3.embed e0))
        (congrArg₂ (· * ·) rfl (congrArg FlockLevel3.embed e1))
    · refine Claims.ZKMal.Masked.sum_fin_range (by rw [hnL]) _ _ fun l hl => ?_
      have hp := (lanes_cellZ z c cell).1 ⟨l, hl⟩ ⟨i, hi⟩
      refine congrArg₂ (· * ·) ?_ (congrArg FlockLevel3.embed hp)
      have hl' : l < 2 ^ z.sch.k0 := by rw [← hl0, ← hnL]; exact hl
      rw [FlockSoundness.Refine.eqTableK_eqList _ l (by simpa using hl'), FlockSoundness.Refine.eqList_eq]
      unfold Composed.eqLane
      refine Claims.ZKMal.Masked.prod_fin_range (by simp; rfl) _ _ fun q hq => ?_
      have hq' : q < z.sch.k0 := hq
      rw [List.getD_eq_getElem _ _ (by simpa using hq')]
      simp only [List.getElem_map, Array.getElem_toList, Array.getElem_map, Array.getElem_range]
      rw [lane_czZk z c r q hq]

/-! ## `LigY1Z` -/

/-- Repetition `r`'s pair's round is `p0Z`'s plus `2 + k₀`. -/
theorem rhoOffZ (z : ZkHidden.ZkTab t) (r : ℕ) : repAt s r + (rhoOff s t).getD 0 = p0Z s t r + 2 + z.sch.k0 := by
  rw [rhoOff_eq (s := s) z.hz]
  unfold ligOff p0Z
  rw [z.hz]
  dsimp only [Option.getD_some]
  omega

/-- **Where Core's coins answer the pair before round `n`**, with no refusal seen, repetition `r`'s restart passes in
the model (`passesZ_of` at the restart's slot `p0Z + k₀ + 4`). -/
theorem restartZ_of (hc : CtxZ s t) (z : ZkHidden.ZkTab t) (c : Message × Live s) {n : ℕ}
    (hn : ¬ RefBeforeZ s t c.2 n) (r : Fin 2) (h : p0Z s t r.val + 3 + z.sch.k0 < n) :
    FlockSoundness.ZK.Session.passes (fun _ : Fin 1 => (tabCZ s t z c).tab) (fun _ => (tabCZ s t z c).rep) 0 r
      .restart :=
  passesZ_of hc z c hn r .restart (by
    show repAt s r.val + (rhoOff s t).getD 0 + 2 ≤ n
    rw [rhoOffZ z r.val]
    omega)

/-- **The source's `y₁'` is the view's** where repetition `r`'s restart passes (`abort` keeps it there). -/
theorem srcZk_y1 (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) (r : Fin 2)
    (hpass : FlockSoundness.ZK.Session.passes (fun _ : Fin 1 => (tabCZ s t z c).tab) (fun _ => (tabCZ s t z c).rep) 0
      r .restart) :
    ((srcZk s t z c w cell 0).rep r.val).y1 = Array.ofFn fun i =>
      Claims.ZKMal.Masked.kVal ((tabCZ s t z c).tab.y1' (witZk z.table t w) (cellRandZk z c cell).1.1
        (cellRandZk z c cell).1.2.1.2.1 r i) := by
  unfold srcZk oZk outExe
  split
  · simp only [srcOf, tabSrcViewC, ↓reduceIte, r.isLt, ↓reduceDIte, tabSrcCutC, repSrcC]
    rfl
  · simp only [srcOf, tabSrcCutC, ↓reduceIte, r.isLt, ↓reduceDIte, repSrcC]
    have hs : (((tabZk z.table t).T (czZk s t z.table c)).tab.abort (sentAt (tabZk z.table t) (czZk s t z.table c))
        (vZk s t z c w cell)).y1 r = some ((vZk s t z c w cell).y1 r) := ite_eq_left hpass
    rw [hs]
    rfl

/-- **The table's `y₁'`**: the witness lanes under `eq(r̄)` plus the pair's coins times the extra lanes. -/
theorem tab_y1Z (z : ZkHidden.ZkTab t) (c : Message × Live s) (W : Witness (tabZk z.table t).S.m)
    (u : (tabCZ s t z c).tab.Mask) (R : Fin 2 → Fin 2 → Fin (tabZk z.table t).z.L → FlockLevel3.GF128) (r : Fin 2)
    (i : Fin (tabZk z.table t).z.L) :
    (tabCZ s t z c).tab.y1' W u R r i =
      ∑ l, Composed.eqLane ((czZk s t z.table c).rest.lane r) l.val *
          FlockLevel3.embed ((tabCZ s t z c).lanes W u l i) +
        (FlockLevel3.GF256.of ((czZk s t z.table c).rho r).1 * FlockLevel3.embed (R r 0 i) +
          FlockLevel3.GF256.of ((czZk s t z.table c).rho r).2 * FlockLevel3.embed (R r 1 i)) := rfl

/-- **The restart's `y₁'` at Core's coins**: where the pair's coins are answered, the packed honest trace folded by the
lane challenges plus the pair's coins times the cell's extra lanes (the deployed `ligY1E`). -/
theorem ligY1Z (z : ZkHidden.ZkTab t) : LigY1Z s t z := by
  intro hc w hw c cell n hn r extras he
  dsimp only
  intro hlt _
  have hS := restartZ_of hc z c hn r hlt
  obtain ⟨hnL, hL', -, -, -, hm⟩ := tabZ_z z
  obtain ⟨-, -, hl0, -, -, -⟩ := Claims.ZKMal.Masked.zkLevel0 z.hz
  rw [hl0] at hnL hm
  have hmL : (stZ t).m = (tabZk z.table t).S.m := by rw [stZ_setup]; rfl
  have hesz : (FlockComplete.embedF (tabLZ t w cell)).size = 2 ^ ((tabZk z.table t).S.m - 7) := by
    simp [FlockComplete.embedF, tabLZ, FlockComplete.JsonRT.packed_size, hmL]
  have hpow : 2 ^ ((tabZk z.table t).S.m - 7) =
      2 ^ z.sch.k0 * 2 ^ (lv0Z z).cols := by
    rw [← pow_add]
    congr 1
    omega
  have hdiv : 2 ^ ((tabZk z.table t).S.m - 7) / 2 ^ z.sch.k0 = 2 ^ (lv0Z z).cols := by
    rw [hpow, Nat.mul_div_cancel_left _ (Nat.two_pow_pos _)]
  have hlen : (((List.range z.sch.k0).map (FlockComplete.LigLock.chS (liveCoin s c.2) (p0Z s t r.val))).map
      FlockSoundness.Refine.gOf).length = z.sch.k0 := by simp
  have htsz : (FlockComplete.LigLock.tabS (liveCoin s c.2) (p0Z s t r.val) (tabLZ t w cell) z.sch.k0).size =
      2 ^ (lv0Z z).cols := by
    rw [Claims.ZKMal.Masked.tabS_foldKs, FlockComplete.Replay.Lg.foldKs_size, hesz]
    simpa using hdiv
  unfold srcLZ
  rw [srcZk_y1 z c w cell r hS]
  apply Array.ext
  · simp only [Array.size_ofFn, Array.size_map, Array.size_range, htsz]
    exact hL'
  · intro i h1 h2
    simp only [Array.size_map, Array.size_range, htsz] at h2
    have hi : i < (tabZk z.table t).z.L := by rw [hL']; exact h2
    rw [Array.getElem_ofFn, Array.getElem_map, Array.getElem_range]
    apply kVal_eq_ofZ
    refine (tab_y1Z z c _ _ _ r ⟨i, hi⟩).trans ?_
    rw [FlockSoundness.Refine.gOf_add, FlockSoundness.Refine.gOf_add, FlockSoundness.Refine.gOf_smul,
      FlockSoundness.Refine.gOf_smul, add_assoc]
    have hit : i < (FlockComplete.LigLock.tabS (liveCoin s c.2) (p0Z s t r.val) (tabLZ t w cell) z.sch.k0).size := by
      rw [htsz]; exact h2
    refine congrArg₂ (· + ·) ?_ ?_
    · show _ = FlockComplete.Replay.Lg.gv _ i
      rw [Claims.ZKMal.Masked.tabS_foldKs, FlockComplete.Replay.Lg.gv_foldKs _ _ i (by
          rw [hesz, List.length_map, List.length_range, hdiv]; exact h2),
        FlockSoundness.foldLoL_eq_sum, hlen]
      refine Claims.ZKMal.Masked.sum_fin_range hnL _ _ fun l hl => ?_
      refine congrArg₂ (· * ·) ?_ ?_
      · rw [FlockSoundness.Refine.eqList_eq]
        unfold Composed.eqLane
        refine Claims.ZKMal.Masked.prod_fin_range (by rw [hlen]; rfl) _ _ fun q hq => ?_
        have hq' : q < z.sch.k0 := hq
        rw [List.getD_eq_getElem _ _ (by simpa using hq')]
        simp only [List.getElem_map, List.getElem_range]
        rw [lane_czZk z c r q hq]
      · have hl' : l < 2 ^ z.sch.k0 := by rw [← hnL]; exact hl
        have hy : l + 2 ^ z.sch.k0 * i < 2 ^ ((tabZk z.table t).S.m - 7) := by
          have hc' : 2 ^ z.sch.k0 * (i + 1) ≤ 2 ^ z.sch.k0 * 2 ^ (lv0Z z).cols :=
            Nat.mul_le_mul_left _ h2
          rw [hpow]
          rw [Nat.mul_succ] at hc'
          omega
        show FlockLevel3.embed (Composed.wordOf (zwZ s t z c w cell) (l + (tabZk z.table t).z.nL * i)) = _
        rw [FlockComplete.Replay.Lg.gv_embedF _ (by
          unfold tabLZ; rw [FlockComplete.JsonRT.packed_size, hmL]; exact hy)]
        refine congrArg FlockLevel3.embed ?_
        have hM7 : 7 ≤ z.table.S.m := by
          have e : z.table.S.m = (tabZk z.table t).S.m := rfl
          omega
        unfold tabLZ
        rw [hnL, hmL]
        exact FlockComplete.wordOf_packed _ _ (zwZ_trace z c w cell) hy hM7
    · have e0 := (lanes_cellZ z c cell).2.1 r 0 ⟨i, hi⟩
      have e1 := (lanes_cellZ z c cell).2.1 r 1 ⟨i, hi⟩
      simp only [Fin.val_zero, Fin.val_one, Nat.add_zero] at e0 e1
      rw [rho_czZk z c r, FlockSoundness.Refine.getElem!_range_map _ hit,
        FlockSoundness.Refine.getElem!_range_map _ hit]
      exact congrArg₂ (· + ·) (congrArg₂ (· * ·) rfl (congrArg FlockLevel3.embed e0))
        (congrArg₂ (· * ·) rfl (congrArg FlockLevel3.embed e1))

/-! ## `LigSaltZ` -/

/-- **The source's levels ≥ 1 salts** where repetition `r`'s restart passes: read back from the string of the reading's
levels ≥ 1 salts the model hands `lig`, the last field of the randomness's `Seeds`. -/
theorem srcZk_hiSalt (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) (r : Fin 2)
    (hpass : FlockSoundness.ZK.Session.passes (fun _ : Fin 1 => (tabCZ s t z c).tab) (fun _ => (tabCZ s t z c).rep) 0
      r .restart) :
    ((srcZk s t z c w cell 0).rep r.val).hiSalt = Claims.ZKMal.Masked.blobSalt z.table.sch.levels
      (Claims.ZKMal.Masked.saltBlob z.table.sch.levels
        (Claims.ZKMal.Masked.hiSalt z.table.sch.levels
          ((cellRandZk z c cell).1.2.2.2.2.2.2.2.2.2.2.2.2.2.2 r))) := by
  unfold srcZk oZk outExe
  split
  · simp only [srcOf, tabSrcViewC, ↓reduceIte, r.isLt, ↓reduceDIte, tabSrcCutC, repSrcC]
    rfl
  · simp only [srcOf, tabSrcCutC, ↓reduceIte, r.isLt, ↓reduceDIte, repSrcC]
    have hs : (((tabZk z.table t).T (czZk s t z.table c)).tab.abort (sentAt (tabZk z.table t) (czZk s t z.table c))
        (vZk s t z c w cell)).lig r = some ((vZk s t z c w cell).lig r) := ite_eq_left hpass
    rw [hs]
    rfl

/-- **Levels ≥ 1's salts at Core's coins**: where the pair's coins are answered, the source's, fitted, are the cell's
(`saltHi_readZ`; the deployed `ligSaltE`). -/
theorem ligSaltZ (z : ZkHidden.ZkTab t) : LigSaltZ s t z := by
  intro hc w hw c cell n hn r extras he hlt _ i hi1 hi2 q hq
  have hS := restartZ_of hc z c hn r hlt
  obtain ⟨-, -, -, -, -, -, hseam, -, -⟩ := FlockSoundness.Discharge.ZkExec.zk_schedule_seams _ _ _ _ z.hz
  have hat : Claims.ZKMal.Masked.HiAt z.table.sch.levels i q := by
    have e : z.table.sch.levels.getD i default = FlockSoundness.Refine.levelOf (z.sch.levels.getD i default) := by
      show (z.sch.levels.toList.map FlockSoundness.Refine.levelOf).getD i default = _
      simp [List.getD_eq_getElem?_getD, Array.getD_eq_getD_getElem?, hi2]
    refine ⟨hi1, ?_, ?_⟩
    · show i < (z.sch.levels.toList.map FlockSoundness.Refine.levelOf).length
      simpa using hi2
    · rw [e, ← (hseam i hi2).2.2.2.2]
      exact hq
  have hms : (stZ t).merkle.saltBytes = 192 := by
    obtain ⟨p, sample, -, hT, hcnt, hs⟩ := hc
    obtain ⟨hst, -, -⟩ := masked_setupHidden hT hcnt hs
    have hm : (stZ t).merkle = _root_.Flock.MerkleScheme.hm96Sha512 := by
      rw [stZ_setup]
      exact FlockSoundness.Discharge.HiddenExec.setupHidden_hm96
        ((FlockSoundness.Discharge.ZkExec.zkTags_merkleLeaf _).trans hT.leaf) hst
    rw [hm]
    rfl
  unfold srcLZ
  rw [srcZk_hiSalt z c w cell r hS, Claims.ZKMal.Masked.LigPf.blobSalt_saltBlob hat, saltHi_readZ z c cell r hat, hms]
  exact fitBytes_fit192Z _

end FlockArgument.Masked
