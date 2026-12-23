import Proofs.Flock.Argument.Masked.Sources.Piop
import Proofs.Flock.Claims.ZK.InnerBatched
import Proofs.Flock.Claims.ZK.InnerTauLig

/-!
# `SrcInnerZ`: the inner proof's values in the source at our table

`SrcInnerZ` (`Masked/Point.lean`) is the deployed `Claims.ZKMal.Masked.InnerSrcE` at one `ZkTab` of `t`, Core's coins
and the window's cell. The deployed proof (`innerSrcE_of` of `InnerSlot`, `InnerTriple`, `InnerBatched`, `InnerTau`,
`InnerY`) reads its x-free cores at the deployed instance; here they are read at ours.

* `innerPreZ_slot`: the shared phases end at the round `czZk` reads `ζ` at (`innerPre_size`).
* `srcZk_inner`, `srcZk_y`: the source's `ρ_in`, `σ_in` and `τ`'s commitment are the model's view's at every coin (a cut
  keeps them), and its `Y` is where the cut sent it (`passesZ_of`: before a round with no refusal seen past `β`'s).
* `maskTape_h`, `maskTape_mu`, `readPadsZ`, `pads_cell`: the cell's pads, read by `exeRead` and by `maskTape`, are the
  same; `readPadsZ` is `Sources/Piop.lean`'s premise `ReadPadsZ`.
* `srcZk_triple`, `srcZk_Y`, `srcZk_tauLeaf`, `srcZ_batched`: four of `InnerSrc`'s fields at the honest pads.
* `srcTauValZ`: `τ`'s value, from its ten rows (`tauRepZ`, `tauLigZ`, `tripleZ`), under `ReadMaskZ`, the reading's
  mask words (`Sources/Piop.lean`).
* **`srcInnerZ`**: `SrcInnerZ` under `ReadMaskZ` (`srcInnerZ_of`).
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

/-- **The source's unguarded inner values are the view's**, at every coin: a cut keeps the triple's openings and `τ`'s
commitment (`Table.cut`), so the source of the view and of the model's abort read the same. -/
theorem srcZk_inner (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) (r : Fin 2) :
    ((srcZk s t z c w cell 0).rep r.val).rhoIn = FlockLevel3.GF128.val ((vZk s t z c w cell).inner r).1 ∧
      ((srcZk s t z c w cell 0).rep r.val).sigmaIn = FlockLevel3.GF128.val ((vZk s t z c w cell).inner r).2 ∧
      ((srcZk s t z c w cell 0).rep r.val).tauCom = (vZk s t z c w cell).tauCom r := by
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

/-- **`ReadPadsZ` holds**: the reading's free pads are the cell's (`exeRead` places pad `k` at `hEmb`'s index `k`), which
are `maskTape`'s (`maskTape_h`). -/
theorem readPadsZ (z : ZkHidden.ZkTab t) : ReadPadsZ s t z := by
  intro c cell r k
  have hz := Claims.ZKMal.Masked.fits_zkTab Claims.ZKMal.Masked.PE z
  have hE64 : (tabZk z.table t).z.nE ≤ 2 ^ 64 := hz.nE
  have hk' : k.val < (tabZk z.table t).z.nE := k.isLt
  have hk : k.val < 2 ^ 64 + 4 := by omega
  show cell.1.2.2.1 r (Claims.ZKMal.Masked.hEmb hz (.inl k)) = _
  rw [show Claims.ZKMal.Masked.hEmb hz (.inl k) = ⟨k.val, hk⟩ from rfl, ← maskTape_h cell r ⟨k.val, hk⟩]

/-- Rep `r`'s `μ` entry `k` on `maskTape`'s tape is the cell's (`exeTape`). -/
theorem maskTape_mu (cell : Claims.ZKMal.Masked.ExeCell) (r : Fin 2) (k : Fin (2 ^ 64 + 4)) :
    fOf ((maskTape cell).mu 0 r.val k.val) = cell.1.2.2.2.2.2.1 r k := by
  show fOf (Claims.ZKMal.Masked.fAt 0 (fun r => Claims.ZKMal.Masked.fAt 0
    ((Claims.ZKMal.Masked.cellAt (fun _ => cell) 0).1.2.2.2.2.2.1 r) k.val) r.val) = _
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
  have hin : (vZk s t z c w cell).inner r =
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
  have tM : ∀ k : Fin (2 ^ 64 + 4), fOf (T.mu 0 r.val k.val) = cell.1.2.2.2.2.2.1 r k := maskTape_mu cell r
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
      Array.ofFn (Claims.ZKMal.Masked.yAt ((vZk s t z c w cell).Y1 r) ((vZk s t z c w cell).Y2 r)) := by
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
  obtain ⟨p, sample, hfit, hT, hcount, hset⟩ := hc
  obtain ⟨h25, h35, -⟩ := ZkExec.zk_schedule_seams _ _ _ _ z.hz
  obtain ⟨hst, -, -⟩ := masked_setupHidden hT hcount hset
  rw [zkCoins_toExec hcount] at hst
  have htg := masked_tags hT
  have hmat := matrices_ctx ⟨p, sample, hfit, hT, hcount, hset⟩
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
      (FlockLevel3.GF128.val ((vZk s t z c w cell).tau r)) (padsZ t z cell r.val).tauSalt := by
  rw [(srcZk_inner z c w cell r).2.2]
  have hy : ZkView.saltBytes ((vZk s t z c w cell).ytau r) = (padsZ t z cell r.val).tauSalt := by
    show ZkView.saltBytes (cell.2.1.2.2 r) = FlockComplete.fitBytes 192 (Claims.ZKMal.Masked.fAt ByteArray.empty
      (fun r => ZkView.saltBytes ((Claims.ZKMal.Masked.cellAt (fun _ => cell) 0).2.1.2.2 r)) r.val)
    rw [Claims.ZKMal.Masked.cellAt_lt _ (by decide), Claims.ZKMal.Masked.fAt_lt _ _ r.isLt,
      Claims.ZKMal.Masked.fitBytes_of_size (Claims.ZKMal.Masked.saltBytes_size _)]
  rw [← hy]
  show ZkView.leafT ((vZk s t z c w cell).tau r) ((vZk s t z c w cell).ytau r) = _
  rfl

/-! ## `τ`'s value -/

/-- **`τ`'s value**: wherever the shared phases reach repetition `r`'s inner proof before a round past its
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
        FlockLevel3.GF128.val ((vZk s t z c w cell).tau r)


section TauVal

open FlockSoundness.ZK

/-- Repetition `r`'s ten constraint rows (`Composed.rowsOf`) on the model's view. -/
noncomputable abbrev rowsZ (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) (c : Message × Live s)
    (w : Claims.Flock.Wit) (cell : Claims.ZKMal.Masked.ExeCell) (r : Fin 2) :
    Fin (7 + 3) → ZkSession.Lin 𝔽 ((tabZk z.table t).z.nE + 4) :=
  Composed.rowsOf z.table t (czZk s t z.table c) r ((vZk s t z c w cell).pre.2.1 r) (vZk s t z c w cell).pre.1
    ((vZk s t z c w cell).pre.2.2.2.2.2 r).1 ((vZk s t z c w cell).pre.2.2.2.2.1 r)

/-- Repetition `r`'s `μ` by pad, at the cell. -/
noncomputable abbrev muZ (z : ZkHidden.ZkTab t) (cell : Claims.ZKMal.Masked.ExeCell) (r : Fin 2) :
    PadIdx (tabZk z.table t).z.nE → 𝔽 :=
  fun i => cell.1.2.2.2.2.2.1 r (Claims.ZKMal.Masked.padEmb' (Claims.ZKMal.Masked.fits_zkTab Claims.ZKMal.Masked.PE z) i)

/-- The view's `τ` is `λ`'s batch against `μ` (`Table.view`; the deployed `viewTauE_eq`). -/
theorem viewTauZ_eq (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) (r : Fin 2) :
    fOf (FlockLevel3.GF128.val ((vZk s t z c w cell).tau r)) =
      ∑ i, ZkSession.batchCoef (Composed.innerGamma z.table t (czZk s t z.table c) r) (rowsZ s t z c w cell r)
        (Composed.padEquiv _ i) * muZ z cell r i :=
  rfl

/-- The batching coins are `czZk`'s, at the round after the inner proof's first (the deployed `gammaE`). -/
theorem gammaZ (z : ZkHidden.ZkTab t) (c : Message × Live s) (r : Fin 2) (k : Fin (7 + 3)) :
    fOf ((FlockComplete.SimInner.cutCoins (liveCoin s c.2)
        (repAt s r.val + ligOff s t (Claims.ZKMal.Masked.innerOff 0))).cg k.val) =
      Composed.innerGamma z.table t (czZk s t z.table c) r k := by
  have h1 : ligOff s t (Claims.ZKMal.Masked.innerOff 1) = ligOff s t (Claims.ZKMal.Masked.innerOff 0) + 1 := by
    unfold ligOff Claims.ZKMal.Masked.innerOff; rw [z.hz]; dsimp only; omega
  show fOf (liveCoin s c.2 (repAt s r.val + ligOff s t (Claims.ZKMal.Masked.innerOff 0) + 1) k.val) =
    fOf (liveCoin s c.2 (repAt s r.val + ligOff s t (Claims.ZKMal.Masked.innerOff 1)) k.val)
  rw [h1, Nat.add_assoc]

/-- The honest pads' `μ` by layout index is the cell's by pad (the deployed `muE_eq`). -/
theorem muZ_eq (z : ZkHidden.ZkTab t) (cell : Claims.ZKMal.Masked.ExeCell) (r : Fin 2)
    (i : PadIdx (tabZk z.table t).z.nE) :
    fOf (padsZ t z cell r.val).mu[(Composed.padEquiv _ i).val]! = muZ z cell r i := by
  have hz := Claims.ZKMal.Masked.fits_zkTab Claims.ZKMal.Masked.PE z
  have hE64 : (tabZk z.table t).z.nE ≤ 2 ^ 64 := hz.nE
  have hlt := (Composed.padEquiv _ i).isLt
  have hlen : (layZ t z).len = (tabZk z.table t).z.nE + 4 := by
    rw [layZ_eq]
    show (Composed.layOf z.table t).len = (Composed.layOf z.table t).len - 4 + 4
    simp only [_root_.Flock.Zk.PadLayout.len, _root_.Flock.Zk.PadLayout.tw]
    omega
  rw [Claims.ZKMal.Masked.padEquiv_val] at hlt ⊢
  have hms : (padsZ t z cell r.val).mu.size = (layZ t z).len := by simp [FlockComplete.padsOf]
  rw [getElem!_pos _ _ (by rw [hms, hlen]; exact hlt)]
  have hm : (padsZ t z cell r.val).mu[Composed.padIdx i]'(by rw [hms, hlen]; exact hlt) =
      (maskTape cell).mu 0 r.val (Composed.padIdx i) := by
    simp [FlockComplete.padsOf]
  rw [hm]
  exact maskTape_mu cell r ⟨Composed.padIdx i, by omega⟩

/-- **The triple's three rows are `rowsOf`'s last three** at the view's `ρ_in`, `σ_in` (`srcZk_triple`, `triple_coef`;
the deployed `tripleE`). -/
theorem tripleZ (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) (r : Fin 2) (q : Fin 3) (i : Fin ((tabZk z.table t).z.nE + 4)) :
    fOf ((_root_.Flock.Zk.triple (layZ t z)
        ((FlockComplete.SimInner.cutCoins (liveCoin s c.2)
          (repAt s r.val + ligOff s t (Claims.ZKMal.Masked.innerOff 0))).ce 0)
        (FlockComplete.Replay.InZ.rho (layZ t z) (padsZ t z cell r.val) (FlockComplete.SimInner.cutCoins
          (liveCoin s c.2) (repAt s r.val + ligOff s t (Claims.ZKMal.Masked.innerOff 0))))
        (FlockComplete.Replay.InZ.sigma (layZ t z) (padsZ t z cell r.val)))[q.val]!).2.a[i.val]! =
      (rowsZ s t z c w cell r (Fin.natAdd 7 q)).coef i := by
  obtain ⟨h1, h2, -⟩ := srcZk_inner z c w cell r
  obtain ⟨e1, e2⟩ := srcZk_triple z c w cell r
  have hρ : fOf (FlockComplete.Replay.InZ.rho (layZ t z) (padsZ t z cell r.val) (FlockComplete.SimInner.cutCoins
      (liveCoin s c.2) (repAt s r.val + ligOff s t (Claims.ZKMal.Masked.innerOff 0)))) =
      ((vZk s t z c w cell).pre.2.2.2.2.1 r).1 := by
    rw [← e1, h1]
    rfl
  have hσ : fOf (FlockComplete.Replay.InZ.sigma (layZ t z) (padsZ t z cell r.val)) =
      ((vZk s t z c w cell).pre.2.2.2.2.1 r).2 := by
    rw [← e2, h2]
    rfl
  have hε : fOf ((FlockComplete.SimInner.cutCoins (liveCoin s c.2)
      (repAt s r.val + ligOff s t (Claims.ZKMal.Masked.innerOff 0))).ce 0) =
      Composed.innerEps z.table t (czZk s t z.table c) r := rfl
  have hhab : (layZ t z).hab = (tabZk z.table t).z.nE := by
    rw [layZ_eq]
    show _ = (Composed.layOf z.table t).len - 4
    simp only [_root_.Flock.Zk.PadLayout.len, _root_.Flock.Zk.PadLayout.tw]
    omega
  rw [Claims.ZKMal.Masked.triple_coef _ hhab, hε, hρ, hσ]
  show _ = (Fin.append _ _ (Fin.natAdd 7 q) : ZkSession.Lin FlockLevel3.GF128 _).coef i
  rw [Fin.append_right, layZ_eq]

/-! ### Rows `0`–`4`: the replay's rows -/

/-- The replay's zerocheck coins on Core's answers are `zcCoins` at Core's coins (the deployed `coinsAt_respOf`). -/
theorem coinsAt_live (ω : Live s) (L : ℕ) :
    FlockComplete.Replay.Zc.coinsAt (liveAnswers s ω) L = FlockComplete.zcCoins (liveCoin s ω) L := by
  simp only [FlockComplete.Replay.Zc.coinsAt, FlockComplete.zcCoins]
  rfl

/-- The same for the lincheck's coins (the deployed `lcCoinsAt_respOf`). -/
theorem lcCoinsAt_live (ω : Live s) (L k : ℕ) :
    FlockComplete.Replay.Lc.coinsAt (liveAnswers s ω) L k = FlockComplete.lcCoins (liveCoin s ω) L k := by
  simp only [FlockComplete.Replay.Lc.coinsAt, FlockComplete.lcCoins]
  rfl

/-- The view's masked message `k` of repetition `r` is the source's (`srcZk_masked`; the deployed `viewMasked`). -/
theorem viewMaskedZ (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) (r : Fin 2) (k : ℕ) :
    (Composed.msgAt ((vZk s t z c w cell).pre.2.1 r) k).val = ((srcZk s t z c w cell 0).rep r.val).masked k := by
  unfold Composed.msgAt
  split_ifs with h
  · exact (srcZk_masked z c w cell r h).symm
  · unfold srcZk oZk outExe
    split <;> simp only [srcOf, tabSrcViewC, ↓reduceIte, r.isLt, ↓reduceDIte, tabSrcCutC, repSrcC, h] <;>
      exact FlockLevel3.GF128.zero_eq

section Rows

variable (hc : CtxZ s t) {z : ZkHidden.ZkTab t} (hR : ReadMaskZ s t z) (c : Message × Live s)
  (w : Claims.Flock.Wit) (cell : Claims.ZKMal.Masked.ExeCell) (r : Fin 2)

include hc hR

/-- **The masked zerocheck proof** the prover sends is `zcOf` on the view's masked values (Piop's `srcZ_r1ab` …
`srcZ_fc`; the deployed `zc_eq`). -/
theorem zcZ_eq :
    FlockComplete.Replay.ZcZ.proof (layZ t z) (padsZ t z cell r.val).h t.m (zcZ s c r) (trZ t w cell) =
      Composed.zcOf z.table t ((vZk s t z c w cell).pre.2.1 r) := by
  have hP := readPadsZ (s := s) z
  unfold FlockComplete.Replay.ZcZ.proof Composed.zcOf
  congr 1
  · refine Array.ext (by simp [FlockComplete.Replay.ZcZ.r1ab]) fun i h1 h2 => ?_
    have hi : i < 64 := by simpa [FlockComplete.Replay.ZcZ.r1ab] using h1
    simp only [FlockComplete.Replay.ZcZ.r1ab, Array.getElem_map, Array.getElem_range]
    rw [viewMaskedZ]
    exact (srcZ_r1ab hc hR hP c w cell r hi).symm
  · refine Array.ext (by simp [FlockComplete.Replay.ZcZ.r1c]) fun i h1 h2 => ?_
    have hi : i < 64 := by simpa [FlockComplete.Replay.ZcZ.r1c] using h1
    simp only [FlockComplete.Replay.ZcZ.r1c, Array.getElem_map, Array.getElem_range]
    rw [viewMaskedZ]
    exact (srcZ_r1c hc hR hP c w cell r hi).symm
  · refine (Claims.ZKMal.Masked.arr_eq_pushes (by simp) fun k hk => ?_).symm
    rw [getElem!_pos _ k (by simpa using hk), Array.getElem_map, Array.getElem_range, viewMaskedZ, viewMaskedZ]
    exact Prod.ext (srcZ_ml0 hc hR hP c w cell r hk) (srcZ_ml1 hc hR hP c w cell r hk)
  · rw [viewMaskedZ]
    have e := srcZ_fa hc hR hP c w cell r
    rw [layZ_eq] at e ⊢
    exact e.symm
  · rw [viewMaskedZ]
    have e := srcZ_fb hc hR hP c w cell r
    rw [layZ_eq] at e ⊢
    exact e.symm
  · rw [viewMaskedZ]
    have e := srcZ_fc hc hR hP c w cell r
    rw [layZ_eq] at e ⊢
    exact e.symm

/-- **The masked lincheck rounds** are `lcRoundsOf` on the view, where the circuit's fold returns (Piop's `srcZ_lc`;
the deployed `lcRounds_eq`). -/
theorem lcRoundsZ_eq {full : Array _root_.Flock.F128}
    (hfold : t.circuitFold.fold ((lcZ s t z c r).ca 0)
      (_root_.Flock.skipWeights (FlockComplete.Replay.Zc.out z.table.S.m (zcZ s c r) (trZ t w cell)).z)
      ((FlockComplete.Replay.Zc.out z.table.S.m (zcZ s c r) (trZ t w cell)).rho.extract 0
        (t.circuitFold.kLog - 6)) = .ok full) :
    FlockComplete.Replay.pushes (FlockComplete.Replay.LcZ.msg (layZ t z) (padsZ t z cell r.val).h t.circuitFold t.m
        (trZ t w cell) (FlockComplete.Replay.Zc.out t.m (zcZ s c r) (trZ t w cell)) full (lcZ s t z c r))
      (t.circuitFold.kLog - 6) =
    Composed.lcRoundsOf z.table t ((vZk s t z c w cell).pre.2.1 r) := by
  have hP := readPadsZ (s := s) z
  refine (Claims.ZKMal.Masked.arr_eq_pushes (by simp [Composed.lcRoundsOf]; rfl) fun k hk => ?_).symm
  have hk' : k < t.c.kLog - 6 := hk
  rw [Composed.lcRoundsOf, getElem!_pos _ k (by simpa using hk'), Array.getElem_map, Array.getElem_range, viewMaskedZ,
    viewMaskedZ]
  have e0 := srcZ_lc hc hR hP c w cell r 0 hfold hk'
  have e1 := srcZ_lc hc hR hP c w cell r 1 hfold hk'
  simp only [Fin.val_zero, Fin.val_one, ↓reduceIte, one_ne_zero] at e0 e1
  rw [layZ_eq] at e0 e1 ⊢
  exact Prod.ext e0 e1

/-- **The masked `z_partial`** is `zPartialOf` on the view (Piop's `srcZ_zp`; the deployed `zp_eq`). -/
theorem zpZ_eq :
    FlockComplete.Replay.LcZ.zp (layZ t z) (padsZ t z cell r.val).h t.circuitFold t.m (trZ t w cell)
        (FlockComplete.Replay.Zc.out t.m (zcZ s c r) (trZ t w cell)) (lcZ s t z c r) =
      Composed.zPartialOf z.table t ((vZk s t z c w cell).pre.2.1 r) := by
  have hP := readPadsZ (s := s) z
  refine Array.ext (by simp [FlockComplete.Replay.LcZ.zp, Composed.zPartialOf]) fun i h1 h2 => ?_
  have hi : i < 64 := by simpa [FlockComplete.Replay.LcZ.zp] using h1
  simp only [FlockComplete.Replay.LcZ.zp, Composed.zPartialOf, Array.getElem_map, Array.getElem_range]
  rw [viewMaskedZ]
  have e := srcZ_zp hc hR hP c w cell r hi
  rw [layZ_eq] at e ⊢
  exact e.symm

omit hR in
/-- The masked table's Merkle scheme is `hm96-sha512`. -/
theorem hm96Z : t.merkle = _root_.Flock.MerkleScheme.hm96Sha512 := by
  obtain ⟨p, sample, -, hT, hcount, hset⟩ := hc
  obtain ⟨hst, -, -⟩ := masked_setupHidden hT hcount hset
  rw [zkCoins_toExec hcount] at hst
  exact FlockSoundness.Discharge.Hidden.setupHidden_hm96 (masked_tags hT).leaf hst

/-- **The replay's rows** (rows `0`–`4`): where the shared phases reach repetition `r`'s inner proof, the constraints
they hand it begin with the replay's three and the two ring-switch rows, which are `rowsOf`'s first five on the view by
coefficient, each of the layout's length. The run is the session's (`innerPre_cutE`), `innerPre_split` splits it, and
the replay's rows (`replay_zerocheck`, `replay_lincheck`, `replay_values`) read the masked proof (`zcZ_eq`,
`lcRoundsZ_eq`, `zpZ_eq`) under `czZk`'s coins (`replay_coins`), the folded entries `combvOf` (`folded_unique`). The
deployed `tauRep`, at Core's coins and the cell. -/
theorem tauRepZ {n : ℕ} {dom : ByteArray} {cm0 : FlockComplete.Commit} {ic : FlockComplete.InnerCommit}
    {extras : Array _root_.Flock.Claim} {l : Array Hash.Msg}
    (hl : l.size = repAt s r.val)
    {o : _root_.Flock.F128 × _root_.Flock.Proof × _root_.Flock.Zk.Level0Msgs × Array (String × _root_.Flock.Zk.Lin)}
    {t' : _root_.Flock.Transcript} {l' : Array Hash.Msg}
    (ho : ((FlockComplete.SimInner.innerPre (FlockComplete.asksCut (liveCoin s c.2) n) Claims.ZKMal.Masked.hsE
        (stZ t) z.sch z.tPad r.val dom (trZ t w cell) (FlockComplete.packed (trZ t w cell) (stZ t).m) cm0 extras
        (padsZ t z cell r.val) ic ((maskTape cell).extra 0) ((maskTape cell).lanePad 0) ((maskTape cell).salt 0 r.val)
        ((maskTape cell).nonce 0 r.val) (priorZ s t c.2 r.val) (FlockComplete.MaskRank.masksOf #[t])[0]!).run
        (_root_.Flock.Transcript.init #[] dom)).go l = (Except.ok (o, t'), l')) :
    5 ≤ o.2.2.2.size ∧ ∀ (k : ℕ) (hk : k < 5), (o.2.2.2[k]!).2.a.size = (layZ t z).len ∧
      ∀ i : Fin ((tabZk z.table t).z.nE + 4),
        fOf (o.2.2.2[k]!).2.a[i.val]! = (rowsZ s t z c w cell r ⟨k, by omega⟩).coef i := by
  have hrun' := Claims.ZKMal.Masked.innerPre_cutE (resp := liveAnswers s c.2) (fun _ => rfl)
    _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ l _ _ ho
  rw [stZ_eq] at hrun'
  obtain ⟨h25, -⟩ := ZkExec.zk_schedule_seams _ _ _ _ z.hz
  have hm14 : 14 ≤ (_root_.Flock.Setup.ofCircuit t).m := by
    show 14 ≤ t.m
    omega
  have hmerk : (_root_.Flock.Setup.ofCircuit t).merkle = _root_.Flock.MerkleScheme.hm96Sha512 := hm96Z hc
  obtain ⟨full, lL, lg, zl, rec, tI, lI, rp, x', lgc, hfold, -, hlig, hre, hlgc, ho'⟩ :=
    FlockComplete.ZkTables.innerPre_split (liveAnswers s c.2) _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ hm14 _ l hrun'
  rw [ho']
  rw [hmerk] at hlig
  have hpre := (FlockComplete.Replay.Rs.prefix_loop (i := 0) _ (Nat.zero_le _)).trans
    (FlockComplete.Replay.rec_pre (FlockComplete.JsonRT.ligeritoPZk_rec (liveAnswers s c.2) _ _ _ _ _ _ _ _ _ _ _ _ _ _ _)
      _ _ _ _ hlig)
  have hRg := (FlockComplete.Replay.Agrees.self tI.rounds 0).of_prefix hpre
  obtain ⟨hz, hr, hρ, hα, hβ, hτ, hr'⟩ := FlockComplete.Replay.replay_coins (_root_.Flock.Transcript.init #[] dom) rfl
    (_root_.Flock.Transcript.init tI.rounds dom) rfl hRg
  have h3 := ZkExec.replay_cons_size _ _ _ _ hre
  obtain ⟨h0, h1, -, -⟩ := Composed.ZerocheckMasked.replay_zerocheck _ _ _ _ hm14 hre
  obtain ⟨combv, hcomb, h2, habv, -⟩ := Composed.Lincheck.replay_lincheck _ _ _ _ hm14 hre
  obtain ⟨-, -, hcv⟩ := Composed.RingSwitch.replay_values _ _ _ _ hre
  have hS : z.table.S = FlockSoundness.Refine.stmtOf t z.wf.1 (FlockSoundness.Refine.regionsOf t) := rfl
  have hlc : FlockComplete.ZkTables.lcCoinsR (liveAnswers s c.2) (_root_.Flock.Setup.ofCircuit t) l.size =
      lcZ s t z c r := by
    show FlockComplete.Replay.Lc.coinsAt (liveAnswers s c.2) _ _ = _
    rw [hl]
    rfl
  have ez : Composed.ZerocheckMasked.zAt (_root_.Flock.Transcript.init tI.rounds dom) =
      Composed.zcF z.table t (czZk s t z.table c) r := by
    rw [hz, hl]
    rfl
  have er : _root_.Flock.pinned ++ Composed.ZerocheckMasked.rOuterAt (_root_.Flock.Transcript.init tI.rounds dom) =
      Composed.rF z.table t (czZk s t z.table c) r := by
    rw [hr, hl, rF_czZk z c r]
    rfl
  have eρ : Composed.ZerocheckMasked.rhoAt (_root_.Flock.Transcript.init tI.rounds dom)
      ((_root_.Flock.Setup.ofCircuit t).m - 6) = Composed.rhoF z.table t (czZk s t z.table c) r := by
    rw [rhoF_outZ z c r (trZ t w cell)]
    show _ = FlockComplete.Replay.pushes (zcZ s c r).ρ (t.m - 6)
    exact FlockComplete.Replay.rhoAt_eq _ _ _ fun k hk => by rw [hρ k hk, hl, coinsAt_live]
  have eρ' : Composed.Lincheck.rhoOf (_root_.Flock.Setup.ofCircuit t).m
      (_root_.Flock.Transcript.init tI.rounds dom) = Composed.rhoF z.table t (czZk s t z.table c) r := by
    rw [rhoF_outZ z c r (trZ t w cell)]
    show _ = FlockComplete.Replay.pushes (zcZ s c r).ρ (t.m - 6)
    refine Claims.ZKMal.Masked.arr_eq_pushes (by simp [Composed.Lincheck.rhoOf]; rfl) fun k hk => ?_
    rw [Composed.Lincheck.rhoOf, getElem!_pos _ k (by rw [Array.size_ofFn]; exact hk), Array.getElem_ofFn, hρ k hk, hl,
      coinsAt_live]
  have eα : Composed.Lincheck.coinAt (_root_.Flock.Transcript.init tI.rounds dom)
      (3 + ((_root_.Flock.Setup.ofCircuit t).m - 6)) = (czZk s t z.table c).rest.lcAlpha r := by
    rw [hα, hlc]
    show liveCoin s c.2 (repAt s r.val + 3 + (t.m - 6)) 0 = liveCoin s c.2 (repAt s r.val + (3 + (t.m - 6))) 0
    exact congrArg (fun q => liveCoin s c.2 q 0) (Nat.add_assoc _ _ _)
  have eβ : Composed.Lincheck.coinAt (_root_.Flock.Transcript.init tI.rounds dom)
      (4 + ((_root_.Flock.Setup.ofCircuit t).m - 6)) = (czZk s t z.table c).rest.lcBeta r := by
    rw [hβ, hlc]
    show liveCoin s c.2 (repAt s r.val + 3 + (t.m - 6) + 1) 0 = liveCoin s c.2 (repAt s r.val + (4 + (t.m - 6))) 0
    exact congrArg (fun q => liveCoin s c.2 q 0) (by omega)
  have eτ : Composed.Lincheck.tsOf (_root_.Flock.Setup.ofCircuit t).m (_root_.Flock.Setup.ofCircuit t).kLog
      (_root_.Flock.Transcript.init tI.rounds dom) = Composed.tsF z.table t (czZk s t z.table c) r := by
    rw [tsF_lcZ z c r]
    refine Claims.ZKMal.Masked.arr_eq_pushes (by simp [Composed.Lincheck.tsOf]; rfl) fun k hk => ?_
    rw [Composed.Lincheck.tsOf, getElem!_pos _ k (by rw [Array.size_ofFn]; exact hk), Array.getElem_ofFn, hτ k hk, hlc]
  have er' : Composed.Lincheck.coinAt (_root_.Flock.Transcript.init tI.rounds dom)
      (5 + ((_root_.Flock.Setup.ofCircuit t).m - 6) + ((_root_.Flock.Setup.ofCircuit t).kLog - 6)) =
      (czZk s t z.table c).rest.rPrime r := by
    refine hr'.trans ?_
    rw [hlc]
    show liveCoin s c.2 (repAt s r.val + 3 + (t.m - 6) + 2 + (t.c.kLog - 6)) 0 =
      liveCoin s c.2 (repAt s r.val + (5 + (t.m - 6) + (t.c.kLog - 6))) 0
    exact congrArg (fun q => liveCoin s c.2 q 0) (by omega)
  rw [eα, eβ, show Composed.Lincheck.coinAt (_root_.Flock.Transcript.init tI.rounds dom) 2 =
    Composed.ZerocheckMasked.zAt (_root_.Flock.Transcript.init tI.rounds dom) from rfl, ez, eρ', eτ] at hcomb
  have hcv' : combv = Composed.combvOf z.table t (czZk s t z.table c) r := by
    have hkm := z.table.S.hk
    refine Claims.ZKMal.Masked.folded_unique z.table.S _ (Composed.modelFold z.table.S)
      (hS ▸ FlockSoundness.Refine.stmtOf_fold t z.wf.1 (FlockSoundness.Refine.regionsOf t))
      (Composed.modelFold_realizes _) _ _ _ _ _ _ _ (FlockSoundness.Refine.skipWeights_size _) ?_ hcomb rfl
    simp only [Composed.rhoF, Array.size_extract, Array.size_ofFn]
    show min (z.table.S.kLog - 6) (z.table.S.m - 6) - 0 = z.table.S.kLog - 6
    omega
  rw [hl] at hfold
  simp only [FlockComplete.ZkTables.zcR, coinsAt_live] at hfold
  set Ly := _root_.Flock.Zk.PadLayout.new (_root_.Flock.Setup.ofCircuit t).m (_root_.Flock.Setup.ofCircuit t).kLog
    z.sch.k0 with hLy
  have hLyZ : Ly = layZ t z := by rw [layZ_eq]; rfl
  set P := FlockComplete.ZkTables.proofR (liveAnswers s c.2) (_root_.Flock.Setup.ofCircuit t) (trZ t w cell) l.size
    z.sch Ly (padsZ t z cell r.val).h cm0 full extras (FlockComplete.eraseL lg) with hP
  have hpz : P.zerocheck = Composed.zcOf z.table t ((vZk s t z c w cell).pre.2.1 r) := by
    rw [hP]
    simp only [FlockComplete.ZkTables.proofR]
    rw [coinsAt_live, hl, hLyZ]
    exact zcZ_eq hc hR c w cell r
  have hrd : P.lincheck.rounds = Composed.lcRoundsOf z.table t ((vZk s t z c w cell).pre.2.1 r) := by
    rw [hP]
    simp only [FlockComplete.ZkTables.proofR, FlockComplete.Replay.LcZ.proof, FlockComplete.ZkTables.zcR,
      FlockComplete.ZkTables.lcCoinsR]
    rw [coinsAt_live, lcCoinsAt_live, hl, hLyZ]
    exact lcRoundsZ_eq hc hR c w cell r hfold
  have hzp : P.lincheck.zPartial = Composed.zPartialOf z.table t ((vZk s t z c w cell).pre.2.1 r) := by
    rw [hP]
    simp only [FlockComplete.ZkTables.proofR, FlockComplete.Replay.LcZ.proof, FlockComplete.ZkTables.zcR,
      FlockComplete.ZkTables.lcCoinsR]
    rw [coinsAt_live, lcCoinsAt_live, hl, hLyZ]
    exact zpZ_eq hc hR c w cell r
  rw [hpz, ez] at h0
  rw [hpz, ez, er, eρ] at h1
  rw [hpz, hrd, hzp, eα, eβ, eτ, hcv'] at h2
  rw [hzp, er'] at habv
  rw [hpz] at hcv
  have hsz5 : ∀ B : Array (String × _root_.Flock.Zk.Lin), B.size = 2 → (rp.cons ++ B).size = 5 := fun B hB => by
    rw [Array.size_append, h3, hB]
  refine ⟨?_, fun k hk => ?_⟩
  · rw [Array.size_append, hsz5 _ rfl]
    omega
  rw [ZkExec.append_get!_left _ _ (lt_of_lt_of_eq hk (hsz5 _ rfl).symm), ← hLyZ]
  interval_cases k
  · rw [ZkExec.append_get!_left _ _ (by rw [h3]; omega), h0]
    exact ⟨Composed.size_rowCEval_form _ _ _, fun i => rfl⟩
  · rw [ZkExec.append_get!_left _ _ (by rw [h3]; omega), h1]
    exact ⟨Composed.size_rowAB_form _ _ _ _ _ _, fun i => rfl⟩
  · rw [ZkExec.append_get!_left _ _ (by rw [h3]; omega), h2]
    exact ⟨by simp [Composed.Lincheck.lcFinal, FlockComplete.Replay.lcRunning_size], fun i => rfl⟩
  · rw [ZkExec.append_get!_right _ _ (j := 0) (by rw [h3]) (by simp)]
    show (rp.abValue.addConst _).a.size = Ly.len ∧
      ∀ i : Fin ((tabZk z.table t).z.nE + 4), fOf (rp.abValue.addConst _).a[i.val]! = _
    rw [Claims.ZKMal.Masked.addConst_a, habv]
    exact ⟨Composed.ZerocheckMasked.size_combo _ _ _, fun i => rfl⟩
  · rw [ZkExec.append_get!_right _ _ (j := 1) (by rw [h3]) (by simp)]
    show (rp.cValue.addConst _).a.size = Ly.len ∧
      ∀ i : Fin ((tabZk z.table t).z.nE + 4), fOf (rp.cValue.addConst _).a[i.val]! = _
    rw [Claims.ZKMal.Masked.addConst_a, hcv]
    exact ⟨by simp [_root_.Flock.Zk.Lin.masked], fun i => rfl⟩

/-! ### Rows `5`–`6`: level 0's lane rows -/

omit hR in
/-- **Level 0's lane rows** (rows `5`, `6`): where the shared phases reach repetition `r`'s inner proof, the constraints
they hand it are seven, and the last two (`ligeritoConstraints`' limbs) are `rowsOf`'s `limbRows` of the model's
`laneRow` by coefficient, each of the layout's length: level 0's record holds Core's coins at the repetition's rounds
(`ligeritoPZk_lanes`), which are `czZk`'s, so `lanesA` gives the rows. The deployed `tauLig`, at Core's coins. -/
theorem tauLigZ {n : ℕ} {dom : ByteArray} {cm0 : FlockComplete.Commit} {ic : FlockComplete.InnerCommit}
    {extras : Array _root_.Flock.Claim} (he : (stZ t).extra (ptsLZ s c.2) = .ok extras) {l : Array Hash.Msg}
    (hl : l.size = repAt s r.val)
    {o : _root_.Flock.F128 × _root_.Flock.Proof × _root_.Flock.Zk.Level0Msgs × Array (String × _root_.Flock.Zk.Lin)}
    {t' : _root_.Flock.Transcript} {l' : Array Hash.Msg}
    (ho : ((FlockComplete.SimInner.innerPre (FlockComplete.asksCut (liveCoin s c.2) n) Claims.ZKMal.Masked.hsE
        (stZ t) z.sch z.tPad r.val dom (trZ t w cell) (FlockComplete.packed (trZ t w cell) (stZ t).m) cm0 extras
        (padsZ t z cell r.val) ic ((maskTape cell).extra 0) ((maskTape cell).lanePad 0) ((maskTape cell).salt 0 r.val)
        ((maskTape cell).nonce 0 r.val) (priorZ s t c.2 r.val) (FlockComplete.MaskRank.masksOf #[t])[0]!).run
        (_root_.Flock.Transcript.init #[] dom)).go l = (Except.ok (o, t'), l')) :
    o.2.2.2.size = 7 ∧ ∀ (k : ℕ) (hk : 5 ≤ k ∧ k < 7), (o.2.2.2[k]!).2.a.size = (layZ t z).len ∧
      ∀ i : Fin ((tabZk z.table t).z.nE + 4),
        fOf (o.2.2.2[k]!).2.a[i.val]! = (rowsZ s t z c w cell r ⟨k, by omega⟩).coef i := by
  have hrun' := Claims.ZKMal.Masked.innerPre_cutE (resp := liveAnswers s c.2) (fun _ => rfl)
    _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ l _ _ ho
  rw [stZ_eq] at hrun' he
  obtain ⟨h25, -⟩ := ZkExec.zk_schedule_seams _ _ _ _ z.hz
  have hm14 : 14 ≤ (_root_.Flock.Setup.ofCircuit t).m := by
    show 14 ≤ t.m
    omega
  have hmerk : (_root_.Flock.Setup.ofCircuit t).merkle = _root_.Flock.MerkleScheme.hm96Sha512 := hm96Z hc
  obtain ⟨full, lL, lg, zl, rec, tI, lI, rp, x', lgc, -, hlL, hlig, hre, hlgc, ho'⟩ :=
    FlockComplete.ZkTables.innerPre_split (liveAnswers s c.2) _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ hm14 _ l hrun'
  rw [ho']
  rw [hmerk] at hlig
  have hz := z.hz
  have hLF := FlockComplete.L0.ligeritoPZk_lanes (liveAnswers s c.2) _ _ _ _ _ _ _ _ _ _ _ _ _ _ _
    (FlockComplete.L0.zkSchedule_n hz) (FlockComplete.zkSchedule_shape hz).1 hlig
  have h3 := ZkExec.replay_cons_size _ _ _ _ hre
  have hk6 := z.wf.1.hk6
  have hx : extras.size = s.spec.points * t.regions.size := by
    rw [FlockDeploy.extraClaims_size he, Nat.mul_comm]
    simp [ptsLZ]
  have hlo : ∀ f : _root_.Flock.Schedule → ℕ, repAt s r.val + ligOff s t f = lL.size + f z.sch := by
    intro f
    unfold ligOff
    rw [z.hz]
    dsimp only
    rw [hlL, hl]
    unfold FlockComplete.piopRoundsZk FlockComplete.ZkTables.piopSends
    have hm' : (_root_.Flock.Setup.ofCircuit t).m = t.m := rfl
    have hk' : (_root_.Flock.Setup.ofCircuit t).fold.kLog = t.c.kLog := rfl
    rw [hm', hk', hx]
    omega
  have hrec := hLF.record
  have hβ : ∀ i, fOf rec.ood[0]!.1 = fOf ((czZk s t z.table c).rest.ood r i) := fun i => by
    rw [hrec]
    show fOf (FlockComplete.coinOf (liveAnswers s c.2 (lL.size + 1)) 0) =
      fOf (liveCoin s c.2 (repAt s r.val + ligOff s t (fun _ => 1)) 0)
    rw [hlo]
    rfl
  have hch : ∀ i (hi : i < z.table.sch.k0), rec.challenges[i]! = (czZk s t z.table c).rest.lane r ⟨i, hi⟩ :=
    fun i hi => by
      rw [hrec]
      show (FlockComplete.ZkTables.Level0.laneCh (liveAnswers s c.2) z.sch.k0 lL.size).toArray[i]! =
        coreK s c.2 (repAt s r.val + ligOff s t fun _ => 2 + i)
      unfold FlockComplete.ZkTables.Level0.laneCh
      rw [getElem!_pos _ i (by simp only [List.size_toArray, List.length_map, List.length_range]; exact hi)]
      simp only [List.getElem_toArray, List.getElem_map, List.getElem_range, FlockComplete.coinKOf, coreK, hlo,
        Nat.add_assoc]
      rfl
  have hρ : rec.rho = (czZk s t z.table c).rho r := by
    rw [hrec]
    show FlockComplete.ZkTables.Level0.laneRho (liveAnswers s c.2) z.sch.k0 lL.size =
      (coreK s c.2 (repAt s r.val + (rhoOff s t).getD 0), coreK s c.2 (repAt s r.val + (rhoOff s t).getD 0 + 1))
    rw [rhoOff_eq z.hz]
    simp only [Option.getD_some]
    rw [hlo]
    unfold FlockComplete.ZkTables.Level0.laneRho
    simp only [FlockComplete.coinKOf, coreK]
    rw [show lL.size + 2 + z.sch.k0 = lL.size + (z.sch.k0 + 2) by omega,
      show lL.size + 3 + z.sch.k0 = lL.size + (z.sch.k0 + 2) + 1 by omega]
    rfl
  have hlen : (Composed.layOf z.table t).len = (tabZk z.table t).z.nE + 4 := by
    show (Composed.layOf z.table t).len = (Composed.layOf z.table t).len - 4 + 4
    simp only [_root_.Flock.Zk.PadLayout.len, _root_.Flock.Zk.PadLayout.tw]
    omega
  obtain ⟨hsz2, hrow⟩ := Claims.ZKMal.Masked.lanesA z.table t (czZk s t z.table c) r ((vZk s t z c w cell).pre.2.1 r)
    (vZk s t z c w cell).pre.1 ((vZk s t z c w cell).pre.2.2.2.2.2 r).1 hlen lg rec zl hβ hch hρ hlgc
  refine ⟨?_, fun k hk => ?_⟩
  · rw [Array.size_append, Array.size_append, h3, hsz2]
    rfl
  · obtain ⟨k', rfl⟩ : ∃ k' : Fin 2, k = 5 + k'.val := ⟨⟨k - 5, by omega⟩, by simp only; omega⟩
    rw [ZkExec.append_get!_right _ _ (j := k'.val) (by rw [Array.size_append, h3]; rfl) (by rw [hsz2]; exact k'.isLt)]
    obtain ⟨hs, hc'⟩ := hrow k'
    refine ⟨hs.trans (by rw [layZ_eq, hlen]; rfl), fun i => (hc' i).trans ?_⟩
    fin_cases k' <;> rfl

end Rows

/-- **`τ`'s value from its ten rows**: the batch `dot (combo γ all).a μ` is `Σ_i λ_i μ_i` term by term (`tau_of_rows`),
the replay's five rows by `tauRepZ`, level 0's two by `tauLigZ`, the triple's three by `tripleZ`, `γ` by `gammaZ` and
`μ` by `muZ_eq` (the deployed `innerTauVal_of`, at Core's coins and the cell). -/
theorem srcTauValZ {z : ZkHidden.ZkTab t} (hR : ReadMaskZ s t z) : SrcTauValZ s t z := by
  intro hc w _ c cell n _ r dom cm0 ic extras he l hl o t' l' ho _
  have hslot := innerPreZ_slot z he hl ho
  obtain ⟨-, hR5⟩ := tauRepZ hc hR c w cell r hl ho
  obtain ⟨hsz, hL7⟩ := tauLigZ hc c w cell r he hl ho
  have hrow : ∀ k (hk : k < 7), (o.2.2.2[k]!).2.a.size = (layZ t z).len ∧ ∀ i : Fin ((tabZk z.table t).z.nE + 4),
      fOf (o.2.2.2[k]!).2.a[i.val]! = (rowsZ s t z c w cell r ⟨k, by omega⟩).coef i :=
    fun k hk => if h5 : k < 5 then hR5 k h5 else hL7 k ⟨by omega, hk⟩
  have hlen : (layZ t z).len = (tabZk z.table t).z.nE + 4 := by
    rw [layZ_eq]
    show (Composed.layOf z.table t).len = (Composed.layOf z.table t).len - 4 + 4
    simp only [_root_.Flock.Zk.PadLayout.len, _root_.Flock.Zk.PadLayout.tw]
    omega
  apply fOf_injective
  rw [viewTauZ_eq, hslot]
  refine Claims.ZKMal.Masked.tau_of_rows (layZ t z) (padsZ t z cell r.val) o.2.2.2 _ _ (rowsZ s t z c w cell r)
    (muZ z cell r) hlen hsz ?_ ?_ (gammaZ z c r) (muZ_eq z cell r)
  · intro k hk
    unfold FlockComplete.Replay.InZ.all
    by_cases h7 : k < 7
    · rw [ZkExec.append_get!_left _ _ (by omega)]
      exact (hrow k h7).1
    · rw [ZkExec.append_get!_right _ _ (j := k - 7) (by omega) (by simp [_root_.Flock.Zk.triple]; omega)]
      exact Claims.ZKMal.Masked.triple_size _ _ _ _ _ (by omega)
  · intro k i
    unfold FlockComplete.Replay.InZ.all
    induction k using Fin.addCases with
    | left k =>
      rw [Fin.val_castAdd, ZkExec.append_get!_left _ _ (by omega)]
      exact (hrow k.val k.isLt).2 i
    | right q =>
      rw [Fin.val_natAdd, ZkExec.append_get!_right _ _ (j := q.val) (by omega) (by simp [_root_.Flock.Zk.triple])]
      exact tripleZ z c w cell r q i

end TauVal

/-! ## `SrcInnerZ` -/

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

/-- **`SrcInnerZ`** where the reading's mask words are the cell's (`ReadMaskZ`). -/
theorem srcInnerZ {z : ZkHidden.ZkTab t} (hR : ReadMaskZ s t z) : SrcInnerZ s t z :=
  srcInnerZ_of (srcTauValZ hR)

end FlockArgument.Masked
