import Proofs.Flock.Argument.Masked.Sources.Guards
import Proofs.Flock.Argument.Masked.Accepts
import Proofs.Flock.Claims.ZK.InnerBatched

/-!
# `SrcInnerZ`: the inner proof's values in the source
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

theorem stZ_eq (t : _root_.Flock.Stmt) : stZ t = _root_.Flock.Setup.ofCircuit t := by
  simp [stZ, FlockDeploy.tabsOf]

/-- **Where the shared phases reach repetition `r`'s inner proof**: begun at the repetition's first round, a run of
`innerPre` answered by Core's coins that returns has sent the repetition's PIOP and Ligerito, so the inner proof begins at
the round `czZk` reads `ζ` at (`ligOff` at `innerOff 0`). -/
theorem innerPreZ_slot (z : ZkHidden.ZkTab t) {ω : Live s} {n r : ℕ} {dom : ByteArray} {tr : FlockComplete.Trace}
    {tb : Array _root_.Flock.F128} {cm0 : FlockComplete.Commit} {extras : Array _root_.Flock.Claim}
    (he : (stZ t).extra (ptsLZ s ω) = .ok extras) {pads : FlockComplete.PadsZk} {ic : FlockComplete.InnerCommit}
    {extra lanePad : ℕ → ℕ → _root_.Flock.F128} {salt : ℕ → ℕ → ByteArray} {nonce : ℕ → ℕ → UInt64}
    {prior : Array (List _root_.Flock.F128)} {words : List ℕ} {l : Array Hash.Msg} (hl : l.size = repAt s r)
    {o : _root_.Flock.F128 × _root_.Flock.Proof × _root_.Flock.Zk.Level0Msgs × Array (String × _root_.Flock.Zk.Lin)}
    {t' : _root_.Flock.Transcript} {l' : Array Hash.Msg}
    (ho : ((FlockComplete.SimInner.innerPre (FlockComplete.asksCut (liveCoin s ω) n) Claims.ZKMal.Masked.hsE (stZ t)
      z.sch z.tPad r dom tr tb cm0 extras pads ic extra lanePad salt nonce prior words).run
        (_root_.Flock.Transcript.init #[] dom)).go l = (.ok (o, t'), l')) :
    l'.size = repAt s r + ligOff s t (Claims.ZKMal.Masked.innerOff 0) := by
  obtain ⟨h25, -, hsm, hk0, -, ⟨hn7, h2, -⟩, hlv, -, -⟩ := ZkExec.zk_schedule_seams _ _ _ _ z.hz
  have hk6 := z.wf.1.hk6
  have hsz := FlockComplete.SimInner.innerPre_size (liveCoin s ω) n (liveAnswers s ω) (fun _ => rfl)
    _root_.Flock.Sha512.hash _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ (by rw [stZ_eq]; show 14 ≤ t.m; omega)
    (by omega) hk0 h2 (fun i hi => (hlv i hi).q_ne_zero) ho
  rw [stZ_eq] at he hsz
  have hx : extras.size = t.regions.size * (ptsLZ s ω).size := FlockDeploy.extraClaims_size he
  have hp : (ptsLZ s ω).size = s.spec.points := by simp [ptsLZ]
  unfold ligOff
  rw [z.hz]
  dsimp only
  rw [hsz, hl]
  unfold FlockComplete.piopZk FlockComplete.piopRoundsZk Claims.ZKMal.Masked.innerOff
  have hm' : (_root_.Flock.Setup.ofCircuit t).m = t.m := rfl
  have hk' : (_root_.Flock.Setup.ofCircuit t).fold.kLog = t.c.kLog := rfl
  rw [hm', hk', hx, hp]
  have : 14 ≤ t.m := by omega
  rw [Nat.mul_comm]
  omega

/-- The model's honest view at the table, Core's coins, the witness and the window's cell (`outExe`'s view). -/
noncomputable abbrev viewZ (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) (c : Message × Live s)
    (w : Claims.Flock.Wit) (cell : Claims.ZKMal.Masked.ExeCell) :
    ((tabZk z.table t).T (czZk s t z.table c)).tab.View :=
  ((tabZk z.table t).T (czZk s t z.table c)).viewExe (witZk z.table t w) (cellRandZk z c cell).1
    (cellRandZk z c cell).2

/-- **The source's unguarded inner values are the view's**, at every coin: a cut keeps the triple's openings and `τ`'s
commitment (`Table.cut`), so the source of the view and of the model's abort read the same. -/
theorem srcZk_inner (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) (r : Fin 2) :
    ((srcZk s t z c w cell 0).rep r.val).rhoIn = FlockLevel3.GF128.val ((viewZ s t z c w cell).inner r).1 ∧
      ((srcZk s t z c w cell 0).rep r.val).sigmaIn = FlockLevel3.GF128.val ((viewZ s t z c w cell).inner r).2 ∧
      ((srcZk s t z c w cell 0).rep r.val).tauCom = (viewZ s t z c w cell).tauCom r := by
  unfold srcZk oZk outExe
  split_ifs <;>
    simp only [srcOf, tabSrcViewC, tabSrcCutC, ↓reduceIte, r.isLt, ↓reduceDIte] <;> exact ⟨rfl, rfl, rfl⟩

/-- **The cell's pads at the tape's layout**: rep `r`'s pad `k` on `maskTape`'s tape is the cell's (`exeTape`). -/
theorem maskTape_h (cell : Claims.ZKMal.Masked.ExeCell) (r : Fin 2) (k : Fin (2 ^ 64 + 4)) :
    fOf ((maskTape cell).h 0 r.val k.val) = cell.1.2.2.1 r k := by
  show fOf (Claims.ZKMal.Masked.fAt 0 (fun r => Claims.ZKMal.Masked.fAt 0
    ((Claims.ZKMal.Masked.cellAt (fun _ => cell) 0).1.2.2.1 r) k.val) r.val) = _
  rw [Claims.ZKMal.Masked.cellAt_lt _ (by decide), Claims.ZKMal.Masked.fAt_lt _ _ r.isLt]
  exact Claims.ZKMal.Masked.fAt_lt _ _ k.isLt

/-- **The triple's openings in the source are the session's** at the honest pads: the view's `ρ_in`, `σ_in`
(`Table.innerMsg` of the cell's free pads) are `ε·h_fa + h_tx` and `h_fb + h_ty` at `maskTape`'s pads, `ε` the coin
`czZk` reads `ζ` at (the deployed `innerTriple`, at the cell). -/
theorem srcZk_triple (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) (r : Fin 2) :
    ((srcZk s t z c w cell 0).rep r.val).rhoIn =
        FlockComplete.Replay.InZ.rho (layZ t z) (padsZ t z cell r.val)
          (FlockComplete.SimInner.cutCoins (liveCoin s c.2) (repAt s r.val + ligOff s t (Claims.ZKMal.Masked.innerOff 0))) ∧
      ((srcZk s t z c w cell 0).rep r.val).sigmaIn =
        FlockComplete.Replay.InZ.sigma (layZ t z) (padsZ t z cell r.val) := by
  obtain ⟨h1, h2, -⟩ := srcZk_inner z c w cell r
  rw [h1, h2]
  have hLy : layZ t z = _root_.Flock.Zk.PadLayout.new t.m t.c.kLog z.sch.k0 := by
    rw [layZ, stZ_eq]; rfl
  unfold padsZ
  rw [hLy]
  set L := _root_.Flock.Zk.PadLayout.new t.m t.c.kLog z.sch.k0 with hL
  have hz := Claims.ZKMal.Masked.fits_zkTab Claims.ZKMal.Masked.PE z
  have hE : (tabZk z.table t).z.nE = L.hab := by
    show L.len - 4 = L.hab
    simp only [_root_.Flock.Zk.PadLayout.len, _root_.Flock.Zk.PadLayout.tw]
    omega
  have hfa : L.fa < L.fb := by simp only [_root_.Flock.Zk.PadLayout.fb]; omega
  have hfb : L.fb < L.hab := Composed.ZerocheckMasked.fb_lt_hab L
  have htx : L.tx = L.hab + 1 := rfl
  have hty : L.ty = L.hab + 2 := rfl
  have htw : L.tw = L.hab + 3 := rfl
  have hlen : L.len = L.hab + 4 := rfl
  have hget0 : ∀ k, k < L.len → k ≠ L.hab → k ≠ L.tw →
      (FlockComplete.padsOf (maskTape cell) 0 r.val L).h[k]! = (maskTape cell).h 0 r.val k :=
    fun k hk h1 h2 => FlockComplete.padsOf_get _ _ _ L k hk h1 h2
  have hEv : ∀ b : Fin 2, (Claims.ZKMal.Masked.hEmb hz (.inr b)).val = L.hab + 1 + b.val := fun b => by
    show (tabZk z.table t).z.nE + 1 + b.val = _
    rw [hE]
  have hE64 : (tabZk z.table t).z.nE ≤ 2 ^ 64 := hz.nE
  have hfaE : L.fa < (tabZk z.table t).z.nE := by omega
  have hfbE : L.fb < (tabZk z.table t).z.nE := by omega
  set B := (Claims.ZKMal.Masked.exeRead hz
    (Claims.ZKMal.Masked.hiEmbOf z.table.sch.levels (Claims.ZKMal.Masked.hi_le z)) cell).1 with hB
  have hA : (B.2.2.1 r).1 ⟨L.fa, hfaE⟩ = fOf (FlockComplete.padsOf (maskTape cell) 0 r.val L).h[L.fa]! := by
    rw [hget0 L.fa (by omega) (by omega) (by omega), maskTape_h cell r ⟨L.fa, by omega⟩]
    rfl
  have hB' : (B.2.2.1 r).1 ⟨L.fb, hfbE⟩ = fOf (FlockComplete.padsOf (maskTape cell) 0 r.val L).h[L.fb]! := by
    rw [hget0 L.fb (by omega) (by omega) (by omega), maskTape_h cell r ⟨L.fb, by omega⟩]
    rfl
  have hX : (B.2.2.1 r).2.1 = fOf (FlockComplete.padsOf (maskTape cell) 0 r.val L).h[L.tx]! := by
    rw [hget0 L.tx (by omega) (by omega) (by omega),
      show L.tx = (Claims.ZKMal.Masked.hEmb hz (.inr 0)).val by rw [hEv]; rfl, maskTape_h]
    rfl
  have hY : (B.2.2.1 r).2.2 = fOf (FlockComplete.padsOf (maskTape cell) 0 r.val L).h[L.ty]! := by
    rw [hget0 L.ty (by omega) (by omega) (by omega),
      show L.ty = (Claims.ZKMal.Masked.hEmb hz (.inr 1)).val by rw [hEv]; rfl, maskTape_h]
    rfl
  have hin : (viewZ s t z c w cell).inner r =
      ((tabZk z.table t).T (czZk s t z.table c)).tab.innerMsg r (B.2.2.1 r) := rfl
  rw [hin]
  refine ⟨fOf_injective ?_, fOf_injective ?_⟩
  · show fOf (liveCoin s c.2 (repAt s r.val + ligOff s t (Claims.ZKMal.Masked.innerOff 0)) 0) *
        (B.2.2.1 r).1 ⟨L.fa, hfaE⟩ + (B.2.2.1 r).2.1 =
      fOf (liveCoin s c.2 (repAt s r.val + ligOff s t (Claims.ZKMal.Masked.innerOff 0)) 0 *
        (FlockComplete.padsOf (maskTape cell) 0 r.val L).h[L.fa]! +
        (FlockComplete.padsOf (maskTape cell) 0 r.val L).h[L.tx]!)
    rw [fOf_add, fOf_mul, hA, hX]
  · show (B.2.2.1 r).1 ⟨L.fb, hfbE⟩ + (B.2.2.1 r).2.2 =
      fOf ((FlockComplete.padsOf (maskTape cell) 0 r.val L).h[L.fb]! +
        (FlockComplete.padsOf (maskTape cell) 0 r.val L).h[L.ty]!)
    rw [fOf_add, hB', hY]

/-! ## `Y` at the cell's pads -/

section YPads

open FlockSoundness.ZK

private theorem get_append_right' (a b : Array _root_.Flock.F128) {k : ℕ} (hk : k < b.size) :
    (a ++ b)[a.size + k]! = b[k]! := by
  rw [getElem!_pos (a ++ b) _ (by simp; omega), getElem!_pos b k hk, Array.getElem_append_right (by omega)]
  simp

private theorem padIdx_lt' {nE : ℕ} (p : PadIdx nE) : Composed.padIdx p < nE + 4 := by
  rcases p with k | j
  · show k.val < nE + 4
    omega
  · show nE + (![1, 2, 0, 3] : Fin 4 → ℕ) j < nE + 4
    fin_cases j <;> simp

private theorem padIdx_yAt_mk {nE : ℕ} (m : ℕ) (hm : m < 4) :
    Composed.padIdx (nE := nE) (.inr ((![2, 0, 1, 3] : Fin 4 → Fin 4) ⟨m, hm⟩)) = nE + m := by
  interval_cases m <;> rfl

/-- **`yAt` is an array's `a + β·m`** where pad `i` is entry `padIdx i` of `a + β·m` and padding symbol `k` entry
`n_E + 4 + k` (the deployed `InnerY`'s private `yAt_eq`). -/
private theorem yAt_eq' {nE nPad : ℕ} (Y1 : PadIdx nE → 𝔽) (Y2 : Fin nPad → 𝔽) (a m : Array _root_.Flock.F128)
    (β : _root_.Flock.F128) (ha : a.size = nE + 4 + nPad)
    (h1 : ∀ i, Y1 i = fOf a[Composed.padIdx i]! + fOf β * fOf m[Composed.padIdx i]!)
    (h2 : ∀ k : Fin nPad, Y2 k = fOf a[nE + 4 + k.val]! + fOf β * fOf m[nE + 4 + k.val]!) :
    Array.ofFn (Claims.ZKMal.Masked.yAt Y1 Y2) = (Array.range a.size).map fun i => a[i]! + β * m[i]! := by
  refine Array.ext (by simp [ha]) fun i hi _ => ?_
  rw [Array.getElem_ofFn, Array.getElem_map, Array.getElem_range]
  unfold Claims.ZKMal.Masked.yAt
  dsimp only
  split_ifs with h h'
  · rw [h1]
    show FlockLevel3.GF128.val (fOf a[i]! + fOf β * fOf m[i]!) = _
    rw [← fOf_mul, ← fOf_add]
    rfl
  · rw [h1, padIdx_yAt_mk, Nat.add_sub_cancel' (by omega), ← fOf_mul, ← fOf_add]
    rfl
  · rw [h2, Fin.val_mk, Nat.add_sub_cancel' (by omega), ← fOf_mul, ← fOf_add]
    rfl

/-- The cell's base at a `ZkTab`'s sizes (`exeRead`'s first part, the base `cellRandZk` reads). -/
noncomputable abbrev baseZ (z : ZkHidden.ZkTab t) (cell : Claims.ZKMal.Masked.ExeCell) :=
  (Claims.ZKMal.Masked.exeRead (Claims.ZKMal.Masked.fits_zkTab Claims.ZKMal.Masked.PE z)
    (Claims.ZKMal.Masked.hiEmbOf z.table.sch.levels (Claims.ZKMal.Masked.hi_le z)) cell).1

/-- **`maskTape`'s pads are the cell's base, entry by entry** (the deployed `InnerY`'s private `pads_exe`, at a
`ZkTab` and one cell): at the layout, `h ‖ pad_h` at pad `i`'s layout index is the table's pad `i` (`hFull`), `μ ‖ pad_μ`
there is the base's `μ`, and entry `n_E + 4 + k` of each is padding symbol `k`. -/
theorem pads_cell (z : ZkHidden.ZkTab t) (cell : Claims.ZKMal.Masked.ExeCell) (r : Fin 2)
    (cz : CoinsZK (tabZk z.table t).Rest) :
    let pd := padsZ t z cell r.val
    (pd.h ++ pd.padH).size = (tabZk z.table t).z.nE + 4 + (tabZk z.table t).z.nPad ∧
      (∀ i, fOf (pd.h ++ pd.padH)[Composed.padIdx i]! = ((tabZk z.table t).T cz).tab.hFull ((baseZ z cell).2.2.1 r) i) ∧
      (∀ i, fOf (pd.mu ++ pd.padMu)[Composed.padIdx i]! = (baseZ z cell).2.2.2.2.2.1 r i) ∧
      (∀ k : Fin (tabZk z.table t).z.nPad, fOf (pd.h ++ pd.padH)[(tabZk z.table t).z.nE + 4 + k.val]! =
        (baseZ z cell).2.2.2.1 r k) ∧
      ∀ k : Fin (tabZk z.table t).z.nPad, fOf (pd.mu ++ pd.padMu)[(tabZk z.table t).z.nE + 4 + k.val]! =
        (baseZ z cell).2.2.2.2.1 r k := by
  intro pd
  have hLy : layZ t z = _root_.Flock.Zk.PadLayout.new t.m t.c.kLog z.sch.k0 := by
    rw [layZ, stZ_eq]; rfl
  have hpd : pd = FlockComplete.padsOf (maskTape cell) 0 r.val (_root_.Flock.Zk.PadLayout.new t.m t.c.kLog z.sch.k0) := by
    show FlockComplete.padsOf _ _ _ (layZ t z) = _
    rw [hLy]
  clear_value pd
  subst hpd
  set T := maskTape cell with hT
  set L := _root_.Flock.Zk.PadLayout.new t.m t.c.kLog z.sch.k0 with hL
  set B := baseZ z cell with hB
  have hz := Claims.ZKMal.Masked.fits_zkTab Claims.ZKMal.Masked.PE z
  have hE64 : (tabZk z.table t).z.nE ≤ 2 ^ 64 := hz.nE
  have hE : (tabZk z.table t).z.nE = L.hab := by
    show L.len - 4 = L.hab
    simp only [_root_.Flock.Zk.PadLayout.len, _root_.Flock.Zk.PadLayout.tw]
    omega
  have hlen : L.len = (tabZk z.table t).z.nE + 4 := by
    rw [hE]
    simp only [_root_.Flock.Zk.PadLayout.len, _root_.Flock.Zk.PadLayout.tw]
  have hfa : L.fa < L.fb := by simp only [_root_.Flock.Zk.PadLayout.fb]; omega
  have hfb : L.fb < L.hab := Composed.ZerocheckMasked.fb_lt_hab L
  have htx : L.tx = L.hab + 1 := rfl
  have hty : L.ty = L.hab + 2 := rfl
  have htw : L.tw = L.hab + 3 := rfl
  have hhs := FlockComplete.padsOf_size T 0 r.val L
  have hpH : (FlockComplete.padsOf T 0 r.val L).padH.size = _root_.Flock.Zk.K_PAD := by
    simp [FlockComplete.padsOf]
  have hms : (FlockComplete.padsOf T 0 r.val L).mu.size = L.len := by simp [FlockComplete.padsOf]
  have hpM : (FlockComplete.padsOf T 0 r.val L).padMu.size = _root_.Flock.Zk.K_PAD := by
    simp [FlockComplete.padsOf]
  have hc : 0 < Claims.Flock.zkTableCap := by decide
  have tH : ∀ k : Fin (2 ^ 64 + 4), fOf (T.h 0 r.val k.val) = cell.1.2.2.1 r k := maskTape_h cell r
  have tM : ∀ k : Fin (2 ^ 64 + 4), fOf (T.mu 0 r.val k.val) = cell.1.2.2.2.2.2.1 r k := fun k => by
    show fOf (Claims.ZKMal.Masked.fAt 0 (fun r => Claims.ZKMal.Masked.fAt 0
      ((Claims.ZKMal.Masked.cellAt (fun _ => cell) 0).1.2.2.2.2.2.1 r) k.val) r.val) = _
    rw [Claims.ZKMal.Masked.cellAt_lt _ hc, Claims.ZKMal.Masked.fAt_lt _ _ r.isLt]
    exact Claims.ZKMal.Masked.fAt_lt _ _ k.isLt
  have tPH : ∀ k : Fin _root_.Flock.Zk.K_PAD, fOf (T.padH 0 r.val k.val) = cell.1.2.2.2.1 r k := fun k => by
    show fOf (Claims.ZKMal.Masked.fAt 0 (fun r => Claims.ZKMal.Masked.fAt 0
      ((Claims.ZKMal.Masked.cellAt (fun _ => cell) 0).1.2.2.2.1 r) k.val) r.val) = _
    rw [Claims.ZKMal.Masked.cellAt_lt _ hc, Claims.ZKMal.Masked.fAt_lt _ _ r.isLt]
    exact Claims.ZKMal.Masked.fAt_lt _ _ k.isLt
  have tPM : ∀ k : Fin _root_.Flock.Zk.K_PAD, fOf (T.padMu 0 r.val k.val) = cell.1.2.2.2.2.1 r k := fun k => by
    show fOf (Claims.ZKMal.Masked.fAt 0 (fun r => Claims.ZKMal.Masked.fAt 0
      ((Claims.ZKMal.Masked.cellAt (fun _ => cell) 0).1.2.2.2.2.1 r) k.val) r.val) = _
    rw [Claims.ZKMal.Masked.cellAt_lt _ hc, Claims.ZKMal.Masked.fAt_lt _ _ r.isLt]
    exact Claims.ZKMal.Masked.fAt_lt _ _ k.isLt
  set pd := FlockComplete.padsOf T 0 r.val L with hpd
  have hsz : (pd.h ++ pd.padH).size = (tabZk z.table t).z.nE + 4 + (tabZk z.table t).z.nPad := by
    rw [Array.size_append, hhs, hpH, hlen]; rfl
  have hget0 : ∀ k, k < L.len → k ≠ L.hab → k ≠ L.tw → pd.h[k]! = T.h 0 r.val k :=
    fun k hk h1 h2 => FlockComplete.padsOf_get T _ _ L k hk h1 h2
  have hget : ∀ k, k < L.len → k ≠ L.hab → k ≠ L.tw → (pd.h ++ pd.padH)[k]! = T.h 0 r.val k :=
    fun k hk h1 h2 => by rw [FlockComplete.get_append_left _ _ (by rw [hhs]; exact hk), hget0 k hk h1 h2]
  have hfaE : L.fa < (tabZk z.table t).z.nE := by omega
  have hfbE : L.fb < (tabZk z.table t).z.nE := by omega
  have hEv : ∀ b : Fin 2, (Claims.ZKMal.Masked.hEmb hz (.inr b)).val = L.hab + 1 + b.val := fun b => by
    show (tabZk z.table t).z.nE + 1 + b.val = _
    rw [hE]
  have hf : ∀ i : PadIdx (tabZk z.table t).z.nE, fOf (pd.h ++ pd.padH)[Composed.padIdx i]! =
      ((tabZk z.table t).T cz).tab.hFull (B.2.2.1 r) i := by
    rintro (k | i)
    · have hk := k.isLt
      show fOf (pd.h ++ pd.padH)[k.val]! = cell.1.2.2.1 r (Claims.ZKMal.Masked.hEmb hz (.inl k))
      rw [hget k.val (by omega) (by omega) (by omega)]
      exact tH (Claims.ZKMal.Masked.hEmb hz (.inl k))
    · fin_cases i
      · show fOf (pd.h ++ pd.padH)[(tabZk z.table t).z.nE + 1]! = cell.1.2.2.1 r (Claims.ZKMal.Masked.hEmb hz (.inr 0))
        rw [hget ((tabZk z.table t).z.nE + 1) (by omega) (by omega) (by omega), ← tH, hEv, hE]
        rfl
      · show fOf (pd.h ++ pd.padH)[(tabZk z.table t).z.nE + 2]! = cell.1.2.2.1 r (Claims.ZKMal.Masked.hEmb hz (.inr 1))
        rw [hget ((tabZk z.table t).z.nE + 2) (by omega) (by omega) (by omega), ← tH, hEv, hE]
        rfl
      · show fOf (pd.h ++ pd.padH)[(tabZk z.table t).z.nE + 0]! =
          cell.1.2.2.1 r (Claims.ZKMal.Masked.hEmb hz (.inl ⟨L.fa, hfaE⟩)) *
            cell.1.2.2.1 r (Claims.ZKMal.Masked.hEmb hz (.inl ⟨L.fb, hfbE⟩))
        rw [FlockComplete.get_append_left _ _ (by rw [hhs]; omega), show (tabZk z.table t).z.nE + 0 = L.hab by omega,
          FlockComplete.padsOf_hab, hget0 L.fa (by omega) (by omega) (by omega),
          hget0 L.fb (by omega) (by omega) (by omega), fOf_mul, tH ⟨L.fa, by omega⟩, tH ⟨L.fb, by omega⟩]
        rfl
      · show fOf (pd.h ++ pd.padH)[(tabZk z.table t).z.nE + 3]! =
          cell.1.2.2.1 r (Claims.ZKMal.Masked.hEmb hz (.inr 0)) * cell.1.2.2.1 r (Claims.ZKMal.Masked.hEmb hz (.inr 1))
        rw [FlockComplete.get_append_left _ _ (by rw [hhs]; omega), show (tabZk z.table t).z.nE + 3 = L.tw by omega,
          FlockComplete.padsOf_tw, hget0 L.tx (by omega) (by omega) (by omega),
          hget0 L.ty (by omega) (by omega) (by omega), fOf_mul, ← tH, ← tH, hEv, hEv]
        rfl
  have hfm : ∀ i : PadIdx (tabZk z.table t).z.nE, fOf (pd.mu ++ pd.padMu)[Composed.padIdx i]! =
      B.2.2.2.2.2.1 r i := by
    intro i
    have hi := padIdx_lt' i
    rw [FlockComplete.get_append_left _ _ (by rw [hms]; omega),
      show pd.mu[Composed.padIdx i]! = T.mu 0 r.val (Composed.padIdx i) from
        Composed.Zerocheck.get_map_range _ (by omega)]
    exact tM (Claims.ZKMal.Masked.padEmb' hz i)
  have hg : ∀ k : Fin (tabZk z.table t).z.nPad, fOf (pd.h ++ pd.padH)[(tabZk z.table t).z.nE + 4 + k.val]! =
      B.2.2.2.1 r k := by
    intro k
    have hk := k.isLt
    rw [show (tabZk z.table t).z.nE + 4 + k.val = pd.h.size + k.val by rw [hhs, hlen],
      get_append_right' _ _ (by rw [hpH]; exact hk),
      show pd.padH[k.val]! = T.padH 0 r.val k.val from Composed.Zerocheck.get_map_range _ hk]
    exact tPH ⟨k.val, hk⟩
  have hgm : ∀ k : Fin (tabZk z.table t).z.nPad,
      fOf (pd.mu ++ pd.padMu)[(tabZk z.table t).z.nE + 4 + k.val]! = B.2.2.2.2.1 r k := by
    intro k
    have hk := k.isLt
    rw [show (tabZk z.table t).z.nE + 4 + k.val = pd.mu.size + k.val by rw [hms, hlen],
      get_append_right' _ _ (by rw [hpM]; exact hk),
      show pd.padMu[k.val]! = T.padMu 0 r.val k.val from Composed.Zerocheck.get_map_range _ hk]
    exact tPM ⟨k.val, hk⟩
  exact ⟨hsz, hf, hfm, hg, hgm⟩

end YPads


/-- **The source's `Y` is the view's** wherever the model's output keeps it: at an admitted coin (the view), and at a
refused one where the cut sent repetition `r`'s `Y` (`Table.cut`). -/
theorem srcZk_y (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) (r : Fin 2)
    (hS : ¬ (tabZk z.table t).Admits (czZk s t z.table c) → (sentAt (tabZk z.table t) (czZk s t z.table c)).fin r) :
    ((srcZk s t z c w cell 0).rep r.val).y =
      Array.ofFn (Claims.ZKMal.Masked.yAt ((viewZ s t z c w cell).Y1 r) ((viewZ s t z c w cell).Y2 r)) := by
  unfold srcZk oZk outExe
  split_ifs with hA
  · simp only [srcOf, tabSrcViewC, tabSrcCutC, ↓reduceIte, r.isLt, ↓reduceDIte, repSrcC,
      Claims.ZKMal.Masked.viewCut, Fin.eta]
  · simp only [srcOf, tabSrcCutC, ↓reduceIte, r.isLt, ↓reduceDIte, repSrcC, FlockSoundness.ZK.Table.abort,
      FlockSoundness.ZK.Table.cut, hS hA, Fin.eta, FlockSoundness.ZK.Table.View.toPre]

/-- **The source's `Y` is the session's** at the honest pads, once `β`'s round is answered before a round with no
refusal seen: the cut sent it (`passesZ_of`), and the view's `Y₁ = h + β·μ`, `Y₂ = pad_h + β·pad_μ` read in `yAt`'s order
are `maskTape`'s `h ‖ pad_h + β·(μ ‖ pad_μ)` (`pads_cell`; the deployed `innerY`, at the cell). -/
theorem srcZk_Y (hc : CtxZ s t) (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) (r : Fin 2) {n : ℕ} (hn : ¬ RefBeforeZ s t c.2 n)
    (hlt : repAt s r.val + ligOff s t (Claims.ZKMal.Masked.innerOff 0) + 2 < n) :
    ((srcZk s t z c w cell 0).rep r.val).y = FlockComplete.Replay.InZ.y (padsZ t z cell r.val)
      (FlockComplete.SimInner.cutCoins (liveCoin s c.2) (repAt s r.val + ligOff s t (Claims.ZKMal.Masked.innerOff 0))) := by
  have hlo : ∀ f : _root_.Flock.Schedule → ℕ, ligOff s t f = FlockComplete.piopRoundsZk s.spec t + f z.sch := by
    intro f; unfold ligOff; rw [z.hz]
  have h2 : ligOff s t (Claims.ZKMal.Masked.innerOff 2) = ligOff s t (Claims.ZKMal.Masked.innerOff 0) + 2 := by
    rw [hlo, hlo]; unfold Claims.ZKMal.Masked.innerOff; omega
  rw [srcZk_y z c w cell r (fun _ => passesZ_of hc z c hn r .inner (by
    show repAt s r.val + (betaOff s t).getD 0 + 1 ≤ n
    rw [betaOff_eq z.hz]
    simp only [Option.getD_some]
    omega))]
  obtain ⟨hsz, hf, hfm, hg, hgm⟩ := pads_cell z cell r (czZk s t z.table c)
  have e : (czZk s t z.table c).beta r =
      liveCoin s c.2 (repAt s r.val + ligOff s t (Claims.ZKMal.Masked.innerOff 0) + 2) 0 := by
    show repCoin s c.2 r.val ((betaOff s t).getD 0) 0 = _
    rw [betaOff_eq z.hz, h2]
    rfl
  refine yAt_eq' _ _ _ _ _ hsz (fun i => ?_) (fun k => ?_)
  · show ((tabZk z.table t).T (czZk s t z.table c)).tab.hFull ((baseZ z cell).2.2.1 r) i +
      fOf ((czZk s t z.table c).beta r) * (baseZ z cell).2.2.2.2.2.1 r i = _
    rw [← hf i, ← hfm i, e]
    rfl
  · show (baseZ z cell).2.2.2.1 r k + fOf ((czZk s t z.table c).beta r) * (baseZ z cell).2.2.2.2.1 r k = _
    rw [← hg k, ← hgm k, e]
    rfl

/-! ## The batched constraint -/

section Batched

/-- **The masked table and a satisfying witness's trace are a table of the deployed completeness** (`TableM`): the
deployed `TableT` without `RegionsFit`, from what `CtxZ` sets up (`masked_setupHidden`), the matrices placed as the model
reads them (`Masked.matrices_of`'s argument, from the setup alone). -/
theorem tableM_of_ctx (hc : CtxZ s t) (z : ZkHidden.ZkTab t) {w : Claims.Flock.Wit} (hw : Traced t w) :
    FlockComplete.ZkTables.TableM t (FlockComplete.traceOf t w.hid.toArray 0) := by
  obtain ⟨p, sample, -, hT, hcount, hset⟩ := hc
  obtain ⟨h25, h35, -⟩ := ZkExec.zk_schedule_seams _ _ _ _ z.hz
  obtain ⟨hst, -, -⟩ := masked_setupHidden hT hcount hset
  rw [zkCoins_toExec hcount] at hst
  have htg := masked_tags hT
  have hpin := masked_pinned hT hcount hset
  have hmat : ∀ a b : Fin (2 ^ t.c.kLog), FlockLevel3.placedA t a b = matA t a.val b.val ∧
      FlockLevel3.placedB t a b = matB t a.val b.val := by
    have S := FlockSoundness.Discharge.Hidden.setupHidden_spec' hst
    have hC := FlockSoundness.Discharge.Hidden.committed_of_commit S.parse
    have hW := hC.netWidths htg.untyped
    have hK := hC.netKinds htg.untyped
    have L := FlockSoundness.Discharge.Hidden.hidden_layout' htg.untyped hst hpin
    exact fun a b => ⟨FlockSoundness.Discharge.Integrate.placedA_eqW hW hK L S.leaf a b,
      FlockSoundness.Discharge.Integrate.placedB_eqW hW hK L S.leaf a b⟩
  have hslots : ∀ r ∈ t.c.ranges.toList, FlockComplete.JsonRT.SlotOk t.c r := by
    obtain ⟨ls, h⟩ := FlockSoundness.Discharge.Hidden.parseCommit_check htg.untyped
      (FlockSoundness.Discharge.Hidden.setupHidden_spec' hst).parse
    exact FlockComplete.JsonRT.hm_check_kinds h
  obtain ⟨wf, h⟩ := hw
  let pr : _root_.Flock.Readable.Parsed :=
    { I := FlockSoundness.Discharge.Recursion.Witness.toExec s.profile.files
      zk := true
      draw := none
      publicInputs := none
      registered := false
      sts := #[t] }
  refine ⟨h25, h35, FlockSoundness.Discharge.Hidden.setupHidden_hm96 htg.leaf hst, pr, w, rfl, ?_, rfl,
    ⟨wf, (FlockSoundness.Discharge.HiddenExec.setupHidden_wf hst).2, hmat⟩, hslots⟩
  rw [_root_.Flock.Readable.relS_relation]
  intro c hc
  obtain rfl : c = 0 := by
    have : pr.sts.size = 1 := rfl
    omega
  refine ⟨⟨rfl, rfl, wf.hk6, wf.hk, wf.pin⟩, ?_⟩
  obtain ⟨g1, g2, g3⟩ := h
  have hA : ((_root_.Flock.Readable.Tab.ofStmt t).toModel ⟨wf.hk6, wf.hk, wf.pin⟩).A₀ = (stmtOf t wf (regionsOf t)).A₀ :=
    funext fun a => funext fun b => (hmat a b).1
  have hB : ((_root_.Flock.Readable.Tab.ofStmt t).toModel ⟨wf.hk6, wf.hk, wf.pin⟩).B₀ = (stmtOf t wf (regionsOf t)).B₀ :=
    funext fun a => funext fun b => (hmat a b).2
  refine ⟨fun o j => ?_, g2, g3⟩
  have := g1 o j
  rw [← hA, ← hB] at this
  exact this

/-- `trZ` is the one-table trace of the masked witness. -/
theorem trZ_eq (t : _root_.Flock.Stmt) (w : Claims.Flock.Wit) (cell : Claims.ZKMal.Masked.ExeCell) :
    trZ t w cell = FlockComplete.traceOf t (maskWZ t w cell).hid.toArray 0 := by
  simp [trZ, FlockComplete.tracesOf]

/-- **Repetition `r`'s outer coins are not `1`** where no refusal is seen before a round past its second: an outer coin
`1` within the round's count is `RefBeforeZ`'s first disjunct, and past the count the coin is `0`. -/
theorem outer_ne_oneZ {ω : Live s} {n : ℕ} (hn : ¬ RefBeforeZ s t ω n) (r : Fin 2) (h : repAt s r.val + 1 < n) :
    ∀ k < t.m - 13, FlockComplete.coinOf (liveAnswers s ω (repAt s r.val + 1)) k ≠ 1 := by
  intro k hk h1
  by_cases hc : k < countAt s (repAt s r.val + 1)
  · exact hn (.inl ⟨r.val, r.isLt, h, k, hk, hc, h1⟩)
  · have h0 : liveCoin s ω (repAt s r.val + 1) k = 0 := liveCoin_past (by omega)
    have h1' : liveCoin s ω (repAt s r.val + 1) k = 1 := h1
    rw [h0] at h1'
    exact absurd h1' (by decide)

/-- **The batched constraint holds at the honest pads** wherever the shared phases reach repetition `r`'s inner proof
before a round past its batching coins with no refusal seen: every constraint they hand the inner proof vanishes at the
pads (the deployed `innerPre_holds` at `TableM`, the outer coins not `1`), so the batch of them and the triple's does
(`innerP_batched`; the deployed `innerBatched`, at Core's coins). -/
theorem srcZ_batched (hc : CtxZ s t) (z : ZkHidden.ZkTab t) {w : Claims.Flock.Wit} (hw : Traced t w)
    (c : Message × Live s) (cell : Claims.ZKMal.Masked.ExeCell) {n : ℕ} (hn : ¬ RefBeforeZ s t c.2 n) (r : Fin 2)
    {dom : ByteArray} {cm0 : FlockComplete.Commit} {ic : FlockComplete.InnerCommit} {extras : Array _root_.Flock.Claim}
    (he : (stZ t).extra (ptsLZ s c.2) = .ok extras) {l : Array Hash.Msg} (hl : l.size = repAt s r.val)
    {o : _root_.Flock.F128 × _root_.Flock.Proof × _root_.Flock.Zk.Level0Msgs × Array (String × _root_.Flock.Zk.Lin)}
    {t' : _root_.Flock.Transcript} {l' : Array Hash.Msg}
    (ho : ((FlockComplete.SimInner.innerPre (FlockComplete.asksCut (liveCoin s c.2) n) Claims.ZKMal.Masked.hsE
        (stZ t) z.sch z.tPad r.val dom (trZ t w cell) (FlockComplete.packed (trZ t w cell) (stZ t).m) cm0 extras
        (padsZ t z cell r.val) ic ((maskTape cell).extra 0) ((maskTape cell).lanePad 0) ((maskTape cell).salt 0 r.val)
        ((maskTape cell).nonce 0 r.val) (priorZ s t c.2 r.val) (FlockComplete.MaskRank.masksOf #[t])[0]!).run
        (_root_.Flock.Transcript.init #[] dom)).go l = (Except.ok (o, t'), l'))
    (hlt : l'.size + 1 < n) :
    ((FlockComplete.Replay.InZ.lin (layZ t z) (padsZ t z cell r.val) o.2.2.2
        (FlockComplete.SimInner.cutCoins (liveCoin s c.2) l'.size)).c +
      _root_.Flock.dot (FlockComplete.Replay.InZ.lin (layZ t z) (padsZ t z cell r.val) o.2.2.2
        (FlockComplete.SimInner.cutCoins (liveCoin s c.2) l'.size)).a (padsZ t z cell r.val).h).isZero = true := by
  obtain ⟨p, sample, hfit, hT, hcount, hset⟩ := hc
  have hslot := innerPreZ_slot z he hl ho
  have hrun := FlockComplete.SimInner.innerPre_ok (liveCoin s c.2) n (liveAnswers s c.2) (fun _ => rfl)
    Claims.ZKMal.Masked.hsE _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ ho
  have hlay : layZ t z = _root_.Flock.Zk.PadLayout.new (_root_.Flock.Setup.ofCircuit t).m
      (_root_.Flock.Setup.ofCircuit t).kLog z.sch.k0 := by rw [layZ, stZ_eq]
  unfold padsZ at hrun ⊢
  rw [hlay] at hrun ⊢
  rw [stZ_eq] at hrun he
  rw [trZ_eq] at hrun
  have hM := tableM_of_ctx ⟨p, sample, hfit, hT, hcount, hset⟩ z (traced_maskW hT hcount hset hw (maskTape cell).mask)
  have hspec := (masked_setupHidden hT hcount hset).2.1
  have hpts : ∀ a ∈ ptsLZ s c.2, a.size = t.mPts := by
    intro a ha
    obtain ⟨q, -, rfl⟩ := Array.mem_map.1 ha
    simp only [Array.size_map, Array.size_range]
    rw [hspec]
    rfl
  have hlo : ligOff s t (Claims.ZKMal.Masked.innerOff 0) = FlockComplete.piopRoundsZk s.spec t +
      Claims.ZKMal.Masked.innerOff 0 z.sch := by unfold ligOff; rw [z.hz]
  have hc1 : ∀ k < t.m - 13, FlockComplete.coinOf (liveAnswers s c.2 (l.size + 1)) k ≠ 1 := by
    rw [hl]
    exact outer_ne_oneZ hn r (by rw [hslot, hlo] at hlt; omega)
  have hcons := FlockComplete.ZkTables.innerPre_holds (liveAnswers s c.2) _root_.Flock.Sha512.hash hM
    (v := (z.sch, z.tPad)) z.hz r.val dom cm0 (ptsLZ s c.2) hpts extras he (maskTape cell) 0 ic _ _ l hc1 hrun
  exact FlockComplete.innerP_batched (maskTape cell) 0 r.val _ hcons _ _

end Batched

/-! ## `τ`'s commitment -/

/-- **The source's `τ` commitment is the view's `τ` committed through SHA-512 under the honest pads' `τ` salt**: the view
commits `τ` under `y_τ` (`leafT`), which the cell holds, and `padsOf` fits the same bytes (the deployed `innerTauLeaf`
and `ytau_saltBytes`, at the cell). -/
theorem srcZk_tauLeaf (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) (r : Fin 2) :
    ((srcZk s t z c w cell 0).rep r.val).tauCom = FlockComplete.Replay.InZ.tcOf _root_.Flock.Sha512.hash
      (FlockLevel3.GF128.val ((viewZ s t z c w cell).tau r)) (padsZ t z cell r.val).tauSalt := by
  rw [(srcZk_inner z c w cell r).2.2]
  have hy : ZkView.saltBytes ((viewZ s t z c w cell).ytau r) = (padsZ t z cell r.val).tauSalt := by
    show ZkView.saltBytes (cell.2.1.2.2 r) = FlockComplete.fitBytes 192 (Claims.ZKMal.Masked.fAt ByteArray.empty
      (fun r => ZkView.saltBytes ((Claims.ZKMal.Masked.cellAt (fun _ => cell) 0).2.1.2.2 r)) r.val)
    rw [Claims.ZKMal.Masked.cellAt_lt _ (by decide), Claims.ZKMal.Masked.fAt_lt _ _ r.isLt,
      Claims.ZKMal.Masked.fitBytes_of_size (Claims.ZKMal.Masked.saltBytes_size _)]
  rw [← hy]
  show ZkView.leafT ((viewZ s t z c w cell).tau r) ((viewZ s t z c w cell).ytau r) = _
  rfl

/-! ## `SrcInnerZ` -/

/-- **`τ`'s value** (open): wherever the shared phases reach repetition `r`'s inner proof before a round past its
batching coins with no refusal seen, the session's `τ` over the constraints they hand it, at the honest pads and Core's
coins, is the model's view's (`Table.view`'s `τ`, `λ`'s batch against `μ`). The deployed `InnerTauVal` at our table. -/
def SrcTauValZ (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) : Prop :=
  CtxZ s t → ∀ w, Traced t w → ∀ (c : Message × Live s) (cell : Claims.ZKMal.Masked.ExeCell) (n : ℕ),
    ¬ RefBeforeZ s t c.2 n → ∀ (r : Fin 2) (dom : ByteArray) (cm0 : FlockComplete.Commit)
      (ic : FlockComplete.InnerCommit) (extras : Array _root_.Flock.Claim),
      (stZ t).extra (ptsLZ s c.2) = .ok extras →
    ∀ l : Array Hash.Msg, l.size = repAt s r.val →
    ∀ o t' l', ((FlockComplete.SimInner.innerPre (FlockComplete.asksCut (liveCoin s c.2) n) Claims.ZKMal.Masked.hsE
        (stZ t) z.sch z.tPad r.val dom (trZ t w cell) (FlockComplete.packed (trZ t w cell) (stZ t).m) cm0 extras
        (padsZ t z cell r.val) ic ((maskTape cell).extra 0) ((maskTape cell).lanePad 0) ((maskTape cell).salt 0 r.val)
        ((maskTape cell).nonce 0 r.val) (priorZ s t c.2 r.val) (FlockComplete.MaskRank.masksOf #[t])[0]!).run
        (_root_.Flock.Transcript.init #[] dom)).go l = (Except.ok (o, t'), l') → l'.size + 1 < n →
      FlockComplete.Replay.InZ.tau (layZ t z) (padsZ t z cell r.val) o.2.2.2
          (FlockComplete.SimInner.cutCoins (liveCoin s c.2) l'.size) =
        FlockLevel3.GF128.val ((viewZ s t z c w cell).tau r)

/-- **`SrcInnerZ` from `τ`'s value**: the shared phases end at the round `czZk` reads `ζ` at (`innerPreZ_slot`), where
the source's triple openings (`srcZk_triple`), `τ`'s commitment (`srcZk_tauLeaf`) and `Y` (`srcZk_Y`) are the session's
at the honest pads, and the batched constraint holds there (`srcZ_batched`). -/
theorem srcInnerZ_of {z : ZkHidden.ZkTab t} (hT : SrcTauValZ s t z) : SrcInnerZ s t z := by
  intro hc w hw c cell n hn r dom cm0 ic extras he l hl o t' l' ho
  have hslot := innerPreZ_slot z he hl ho
  refine ⟨fun _ => ?_, fun hlt => srcZ_batched hc z hw c cell hn r he hl ho hlt, fun hlt => ?_, fun hlt _ => ?_⟩
  · rw [hslot]
    exact srcZk_triple z c w cell r
  · rw [srcZk_tauLeaf, hT hc w hw c cell n hn r dom cm0 ic extras he l hl o t' l' ho hlt]
  · rw [hslot]
    exact srcZk_Y hc z c w cell r hn (by rw [← hslot]; omega)

end FlockArgument.Masked
