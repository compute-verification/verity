import Proofs.Flock.Argument.Masked.Final
import Proofs.Flock.Claims.ZK.FinPads

/-!
# The final return's pads at our table

`OpenedPadsZ` and `RepPadsZ` (`Masked/Final.lean`), the deployed `repOpenRest_pads` at our table:

* `padQZk_opened` (`openedPadsZ`): the pads positions Core's coins query, the inner proof's last round's coins mod the
  pads code's length, are among the model's opened pads positions (`padPos_mem`, `coinedOf_sP_val`).
* `srcZk_pads`: where the model admits Core's coins, the source's pads columns and salt at an opened position are the
  codes of the honest pads and the tape's salt (the deployed `srcV_pads`, by `colPAt_readZ`).
* `padsAt_eqZ`: two inner proofs opening the source's and the honest pads commitment at one last history whose last
  round is the query round open the same columns and salts.
* `repPadsZ`: both repetitions open their pads commitment at their last round (`repCut_padsAt`, `repPZk_padsAt`), the
  query round (`repPZk_exact`), so `padsAt_eqZ`.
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

/-- The pads code's length is the one the honest pads commitment has at `layZ`. -/
theorem padNOf_layZ (z : ZkHidden.ZkTab t) :
    Composed.padNOf z.table t =
      ((layZ t z).len + _root_.Flock.Zk.K_PAD).nextPowerOfTwo * 2 ^ _root_.Flock.Zk.INNER_LOG_INV_RATE := by
  have hlay : layZ t z = _root_.Flock.Zk.PadLayout.new t.m t.c.kLog z.sch.k0 := by
    unfold layZ
    rw [stZ_m, show (stZ t).kLog = t.c.kLog by rw [stZ_setup]; rfl]
  rw [hlay]
  rfl

/-- **Repetition `r`'s queried pads positions at Core's coins are opened positions**: element `e < Q` of the inner
proof's last round, mod the pads code's length, is the tree position of some opened pads position (`padPos_mem`,
`coinedOf_sP_val`). -/
theorem padQZk_opened (z : ZkHidden.ZkTab t) (c : Message × Live s) (r : Fin 2) {e : ℕ}
    (he : e < _root_.Flock.Zk.Q) :
    ∃ a : Fin (tabZk z.table t).z.nQ,
      (((tabZk z.table t).T (czZk s t z.table c)).sP r (.inl a)).val =
        (liveCoin s c.2 (repAt s r.val + ligOff s t (Claims.ZKMal.Masked.innerOff 3)) e).lo.toNat %
          Composed.padNOf z.table t := by
  have hb := padN_boundsZ z
  have hpos : 0 < Composed.padNOf z.table t := lt_of_lt_of_le (by decide) hb.1
  have hjq : (liveCoin s c.2 (repAt s r.val + ligOff s t (Claims.ZKMal.Masked.innerOff 3)) e).lo.toNat %
      Composed.padNOf z.table t ∈ (Composed.bodyOf z.table t).padQueries r (czZk s t z.table c).rest :=
    List.mem_map.2 ⟨_, List.mem_ofFn.2 ⟨⟨e, he⟩, rfl⟩, rfl⟩
  have hlen : ((Composed.bodyOf z.table t).padQueries r (czZk s t z.table c).rest).length ≤ _root_.Flock.Zk.Q := by
    show ((List.ofFn ((czZk s t z.table c).rest.qP r)).map
      fun w => w.lo.toNat % Composed.padNOf z.table t).length ≤ _
    simp
  have hL : max (min (Composed.padNOf z.table t) (2 ^ 63)) _root_.Flock.Zk.Q = Composed.padNOf z.table t := by
    rw [min_eq_left hb.2, max_eq_left hb.1]
  obtain ⟨a, ha⟩ := Claims.ZKMal.Masked.FinRep.padPos_mem
    (L := max (min (Composed.padNOf z.table t) (2 ^ 63)) _root_.Flock.Zk.Q) hlen hjq
    (by rw [hL]; exact Nat.mod_lt _ hpos)
  have hv := Composed.coinedOf_sP_val Claims.ZKMal.Masked.PE z.table t (czZk s t z.table c) hb.1 hb.2 r (.inl a)
  refine ⟨a, ?_⟩
  rw [hv]
  exact ha

/-! ## A copy of a lane step

`colPAt_readZ` is `Sources/Model.lean`'s `padExeZ` but its last step (the pads column and salt before hashing); delete
it when `Sources/Model.lean` states it and proves `padExeZ` from it. -/

/-- **Rep `r`'s pads column and salt at tree position `p` at the cell's reading**: the codes of `h ‖ pad_h` and
`μ ‖ pad_μ` of the cell's pads at `X = p + 1`, and `maskTape cell`'s pads salt `p` fitted to 192 bytes. -/
theorem colPAt_readZ (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) (r : Fin 2) (p : Fin ((tabZk z.table t).z.nQ + (tabZk z.table t).z.nPU)) :
    (((tabZk z.table t).T (czZk s t z.table c)).colPAt (witZk z.table t w) (readZ z cell).1 r p).1 =
        fOf (_root_.Flock.Zk.codeAt ((FlockComplete.padsOf (maskTape cell) 0 r.val
            (_root_.Flock.Zk.PadLayout.new t.m t.c.kLog z.sch.k0)).h ++
          (FlockComplete.padsOf (maskTape cell) 0 r.val (_root_.Flock.Zk.PadLayout.new t.m t.c.kLog z.sch.k0)).padH)
            p.val) ∧
      (((tabZk z.table t).T (czZk s t z.table c)).colPAt (witZk z.table t w) (readZ z cell).1 r p).2 =
        fOf (_root_.Flock.Zk.codeAt ((FlockComplete.padsOf (maskTape cell) 0 r.val
            (_root_.Flock.Zk.PadLayout.new t.m t.c.kLog z.sch.k0)).mu ++
          (FlockComplete.padsOf (maskTape cell) 0 r.val (_root_.Flock.Zk.PadLayout.new t.m t.c.kLog z.sch.k0)).padMu)
            p.val) ∧
      ZkView.saltBytes ((readZ z cell).2.1 (.inr (.inl (r, p)))) =
        FlockComplete.fitBytes 192 ((maskTape cell).innerSalt 0 r.val p.val) := by
  set T := maskTape cell with hT
  set L := _root_.Flock.Zk.PadLayout.new t.m t.c.kLog z.sch.k0 with hLy
  set B : ZkView.Base (tabZk z.table t).z (tabZk z.table t).Hi := (readZ z cell).1 with hB
  have hz := Claims.ZKMal.Masked.fits_zkTab Claims.ZKMal.Masked.PE z
  have hc : 0 < Claims.Flock.zkTableCap := by decide
  have hE : (tabZk z.table t).z.nE = L.hab := by
    show L.len - 4 = L.hab
    simp only [_root_.Flock.Zk.PadLayout.len, _root_.Flock.Zk.PadLayout.tw]
    omega
  have hlen : L.len = (tabZk z.table t).z.nE + 4 := by
    rw [hE]
    simp only [_root_.Flock.Zk.PadLayout.len, _root_.Flock.Zk.PadLayout.tw]
  have hE64 : (tabZk z.table t).z.nE ≤ 2 ^ 64 := hz.nE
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
  have tH : ∀ k : Fin (2 ^ 64 + 4), fOf (T.h 0 r.val k.val) = cell.1.2.2.1 r k := fun k => by
    show fOf (Claims.ZKMal.Masked.fAt 0 (fun r => Claims.ZKMal.Masked.fAt 0 ((Claims.ZKMal.Masked.cellAt (fun _ => cell) 0).1.2.2.1 r) k.val) r.val) = _
    rw [Claims.ZKMal.Masked.cellAt_lt (fun _ => cell) hc, Claims.ZKMal.Masked.fAt_lt _ _ r.isLt]; exact Claims.ZKMal.Masked.fAt_lt _ _ k.isLt
  have tM : ∀ k : Fin (2 ^ 64 + 4), fOf (T.mu 0 r.val k.val) = cell.1.2.2.2.2.2.1 r k := fun k => by
    show fOf (Claims.ZKMal.Masked.fAt 0 (fun r => Claims.ZKMal.Masked.fAt 0 ((Claims.ZKMal.Masked.cellAt (fun _ => cell) 0).1.2.2.2.2.2.1 r) k.val) r.val) = _
    rw [Claims.ZKMal.Masked.cellAt_lt (fun _ => cell) hc, Claims.ZKMal.Masked.fAt_lt _ _ r.isLt]; exact Claims.ZKMal.Masked.fAt_lt _ _ k.isLt
  have tPH : ∀ k : Fin _root_.Flock.Zk.K_PAD, fOf (T.padH 0 r.val k.val) = cell.1.2.2.2.1 r k :=
    fun k => by
      show fOf (Claims.ZKMal.Masked.fAt 0 (fun r => Claims.ZKMal.Masked.fAt 0 ((Claims.ZKMal.Masked.cellAt (fun _ => cell) 0).1.2.2.2.1 r) k.val) r.val) = _
      rw [Claims.ZKMal.Masked.cellAt_lt (fun _ => cell) hc, Claims.ZKMal.Masked.fAt_lt _ _ r.isLt]; exact Claims.ZKMal.Masked.fAt_lt _ _ k.isLt
  have tPM : ∀ k : Fin _root_.Flock.Zk.K_PAD, fOf (T.padMu 0 r.val k.val) = cell.1.2.2.2.2.1 r k :=
    fun k => by
      show fOf (Claims.ZKMal.Masked.fAt 0 (fun r => Claims.ZKMal.Masked.fAt 0 ((Claims.ZKMal.Masked.cellAt (fun _ => cell) 0).1.2.2.2.2.1 r) k.val) r.val) = _
      rw [Claims.ZKMal.Masked.cellAt_lt (fun _ => cell) hc, Claims.ZKMal.Masked.fAt_lt _ _ r.isLt]; exact Claims.ZKMal.Masked.fAt_lt _ _ k.isLt
  have hpl : Composed.padLenOf z.table t = (tabZk z.table t).z.nE + 4 := hlen
  set pd := FlockComplete.padsOf T 0 r.val L with hpd
  have hsz : (pd.h ++ pd.padH).size = (tabZk z.table t).z.nE + 4 + (tabZk z.table t).z.nPad := by
    rw [Array.size_append, hhs, hpH, hlen]; rfl
  have hszm : (pd.mu ++ pd.padMu).size = (tabZk z.table t).z.nE + 4 + (tabZk z.table t).z.nPad := by
    rw [Array.size_append, hms, hpM, hlen]; rfl
  have hget0 : ∀ k, k < L.len → k ≠ L.hab → k ≠ L.tw → pd.h[k]! = T.h 0 r.val k :=
    fun k hk h1 h2 => FlockComplete.padsOf_get T _ _ L k hk h1 h2
  have hget : ∀ k, k < L.len → k ≠ L.hab → k ≠ L.tw → (pd.h ++ pd.padH)[k]! = T.h 0 r.val k :=
    fun k hk h1 h2 => by rw [FlockComplete.get_append_left _ _ (by rw [hhs]; exact hk), hget0 k hk h1 h2]
  have hfaE : L.fa < (tabZk z.table t).z.nE := by omega
  have hfbE : L.fb < (tabZk z.table t).z.nE := by omega
  have hEv : ∀ b : Fin 2, (Claims.ZKMal.Masked.hEmb hz (.inr b)).val = L.hab + 1 + b.val := fun b => by
    show (tabZk z.table t).z.nE + 1 + b.val = _
    rw [hE]
  have hf : ∀ i : ZK.PadIdx (tabZk z.table t).z.nE, fOf (pd.h ++ pd.padH)[Composed.padIdx i]! =
      Composed.padH (nE := (tabZk z.table t).z.nE) ⟨L.fa, hfaE⟩ ⟨L.fb, hfbE⟩ (B.2.2.1 r) i := by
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
          hget0 L.fb (by omega) (by omega) (by omega), FlockSoundness.Refine.fOf_mul, tH ⟨L.fa, by omega⟩, tH ⟨L.fb, by omega⟩]
        rfl
      · show fOf (pd.h ++ pd.padH)[(tabZk z.table t).z.nE + 3]! =
          cell.1.2.2.1 r (Claims.ZKMal.Masked.hEmb hz (.inr 0)) * cell.1.2.2.1 r (Claims.ZKMal.Masked.hEmb hz (.inr 1))
        rw [FlockComplete.get_append_left _ _ (by rw [hhs]; omega), show (tabZk z.table t).z.nE + 3 = L.tw by omega,
          FlockComplete.padsOf_tw, hget0 L.tx (by omega) (by omega) (by omega),
          hget0 L.ty (by omega) (by omega) (by omega), FlockSoundness.Refine.fOf_mul, ← tH, ← tH, hEv, hEv]
        rfl
  have hfm : ∀ i : ZK.PadIdx (tabZk z.table t).z.nE, fOf (pd.mu ++ pd.padMu)[Composed.padIdx i]! = B.2.2.2.2.2.1 r i := by
    intro i
    have hi := Composed.padIdx_lt i
    rw [FlockComplete.get_append_left _ _ (by rw [hms]; omega),
      show pd.mu[Composed.padIdx i]! = T.mu 0 r.val (Composed.padIdx i) from Composed.Zerocheck.get_map_range _ (by omega)]
    exact tM (Claims.ZKMal.Masked.padEmb' hz i)
  have hg : ∀ k : Fin (tabZk z.table t).z.nPad, fOf (pd.h ++ pd.padH)[(tabZk z.table t).z.nE + 4 + k.val]! = B.2.2.2.1 r k := by
    intro k
    have hk := k.isLt
    rw [show (tabZk z.table t).z.nE + 4 + k.val = pd.h.size + k.val by rw [hhs, hlen],
      FlockComplete.get_append_right _ _ (by rw [hpH]; exact hk),
      show pd.padH[k.val]! = T.padH 0 r.val k.val from Composed.Zerocheck.get_map_range _ hk]
    exact tPH ⟨k.val, hk⟩
  have hgm : ∀ k : Fin (tabZk z.table t).z.nPad,
      fOf (pd.mu ++ pd.padMu)[(tabZk z.table t).z.nE + 4 + k.val]! = B.2.2.2.2.1 r k := by
    intro k
    have hk := k.isLt
    rw [show (tabZk z.table t).z.nE + 4 + k.val = pd.mu.size + k.val by rw [hms, hlen],
      FlockComplete.get_append_right _ _ (by rw [hpM]; exact hk),
      show pd.padMu[k.val]! = T.padMu 0 r.val k.val from Composed.Zerocheck.get_map_range _ hk]
    exact tPM ⟨k.val, hk⟩
  have h1 : (((tabZk z.table t).T (czZk s t z.table c)).colPAt (witZk z.table t w) B r p).1 =
      fOf (_root_.Flock.Zk.codeAt (pd.h ++ pd.padH) p.val) := by
    rw [colPAtZ z c, ZkExec.fOf_codeAt _ p.val _ hsz]
    exact Composed.sum_padCode hpl (pd.h ++ pd.padH) (ZkLink.innerPt p.val) _ _ hf hg
  have h2 : (((tabZk z.table t).T (czZk s t z.table c)).colPAt (witZk z.table t w) B r p).2 =
      fOf (_root_.Flock.Zk.codeAt (pd.mu ++ pd.padMu) p.val) := by
    rw [colPAtZ z c, ZkExec.fOf_codeAt _ p.val _ hszm]
    exact Composed.sum_padCode hpl (pd.mu ++ pd.padMu) (ZkLink.innerPt p.val) _ _ hfm hgm
  have hp : p.val < _root_.Flock.Zk.Q + 2 ^ 64 := by
    have h1 := p.isLt
    have h2 : (tabZk z.table t).z.nQ ≤ _root_.Flock.Zk.Q := hz.nQ
    have h3 : (tabZk z.table t).z.nPU ≤ 2 ^ 64 := hz.nPU
    omega
  have hs : ZkView.saltBytes ((readZ z cell).2.1 (.inr (.inl (r, p)))) =
      FlockComplete.fitBytes 192 (T.innerSalt 0 r.val p.val) := by
    show ZkView.saltBytes (cell.2.1.2.1 r (Fin.castLE (Nat.add_le_add hz.nQ hz.nPU) p)) =
      FlockComplete.fitBytes 192 (Claims.ZKMal.Masked.fAt ByteArray.empty (fun r => Claims.ZKMal.Masked.fAt ByteArray.empty
        (fun p => ZkView.saltBytes ((Claims.ZKMal.Masked.cellAt (fun _ => cell) 0).2.1.2.1 r p)) p.val) r.val)
    rw [Claims.ZKMal.Masked.cellAt_lt (fun _ => cell) hc, Claims.ZKMal.Masked.fAt_lt _ _ r.isLt, Claims.ZKMal.Masked.fitBytes_of_size (by rw [Claims.ZKMal.Masked.fAt_lt _ _ hp]; exact Claims.ZKMal.Masked.saltBytes_size _),
      Claims.ZKMal.Masked.fAt_lt _ _ hp]
    rfl
  exact ⟨h1, h2, hs⟩

/-! ## The source's pads columns and salts -/

/-- **The source's pads columns and salt at an opened position are the cell's pads'**: where the model admits Core's
coins, at the tree position of opened pads position `a`, rep `r`'s source reads the codes of `h ‖ pad_h` and
`μ ‖ pad_μ` of the honest pads (`padsZ`) and `maskTape cell`'s pads salt fitted to 192 bytes (the deployed
`srcV_pads`). -/
theorem srcZk_pads (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) (hA : (tabZk z.table t).Admits (czZk s t z.table c)) (r : Fin 2)
    (a : Fin (tabZk z.table t).z.nQ) :
    ((srcZk s t z c w cell 0).rep r.val).ch (((tabZk z.table t).T (czZk s t z.table c)).sP r (.inl a)).val =
        _root_.Flock.Zk.codeAt ((padsZ t z cell r.val).h ++ (padsZ t z cell r.val).padH)
          (((tabZk z.table t).T (czZk s t z.table c)).sP r (.inl a)).val ∧
      ((srcZk s t z c w cell 0).rep r.val).cm (((tabZk z.table t).T (czZk s t z.table c)).sP r (.inl a)).val =
        _root_.Flock.Zk.codeAt ((padsZ t z cell r.val).mu ++ (padsZ t z cell r.val).padMu)
          (((tabZk z.table t).T (czZk s t z.table c)).sP r (.inl a)).val ∧
      ((srcZk s t z c w cell 0).rep r.val).padSalt (((tabZk z.table t).T (czZk s t z.table c)).sP r (.inl a)).val =
        FlockComplete.fitBytes 192 ((maskTape cell).innerSalt 0 r.val
          (((tabZk z.table t).T (czZk s t z.table c)).sP r (.inl a)).val) := by
  set T := (tabZk z.table t).T (czZk s t z.table c) with hT
  have hlay : layZ t z = _root_.Flock.Zk.PadLayout.new t.m t.c.kLog z.sch.k0 := by
    unfold layZ
    rw [stZ_m, show (stZ t).kLog = t.c.kLog by rw [stZ_setup]; rfl]
  obtain ⟨h1, h2, h3⟩ := colPAt_readZ z c w cell r (T.sP r (.inl a))
  have hv : oZk s t z c w cell = .inl (T.viewExe (witZk z.table t w) (cellRandZk z c cell).1 (cellRandZk z c cell).2) := by
    unfold oZk outExe
    rw [ite_eq_left hA]
  have e : T.colPAt (witZk z.table t w) (readZ z cell).1 r (T.sP r (.inl a)) =
      ((T.viewExe (witZk z.table t w) (cellRandZk z c cell).1 (cellRandZk z c cell).2).ch r a,
        (T.viewExe (witZk z.table t w) (cellRandZk z c cell).1 (cellRandZk z c cell).2).cm r a) := by
    unfold ZkView.Coined.colPAt
    simp only [Equiv.symm_apply_apply]
    rfl
  rw [e] at h1 h2
  have es : (T.viewExe (witZk z.table t w) (cellRandZk z c cell).1 (cellRandZk z c cell).2).saltsP r a =
      (readZ z cell).2.1 (.inr (.inl (r, T.sP r (.inl a)))) := by
    set_option maxRecDepth 8000 in rfl
  rw [← es] at h3
  have hat : ∀ {α : Type} (d : α) (f : Fin (tabZk z.table t).z.nQ → α),
      atPC z.table t (czZk s t z.table c) r d f (T.sP r (.inl a)).val = f a := fun d f => by
    unfold atPC
    simp only [Fin.isLt, ↓reduceDIte, Fin.eta, Equiv.symm_apply_apply, hT]
  unfold srcZk
  rw [hv]
  show ((tabSrcViewC z.table t _ _ 0).rep r.val).ch _ = _ ∧ ((tabSrcViewC z.table t _ _ 0).rep r.val).cm _ = _ ∧
    ((tabSrcViewC z.table t _ _ 0).rep r.val).padSalt _ = _
  unfold tabSrcViewC
  rw [ite_eq_left rfl]
  dsimp only
  rw [dite_eq_left r.isLt]
  dsimp only
  rw [hat, hat, hat]
  rw [← hlay] at h1 h2
  simp only [Fin.eta]
  exact ⟨congrArg FlockLevel3.GF128.val h1, congrArg FlockLevel3.GF128.val h2, h3⟩

/-! ## The opened columns and salts -/

/-- **The two inner proofs open the same pads columns and salts**: where the model admits Core's coins, rep `r`'s cut
pads commitment carries the source's columns and salts and the honest one the codes of the honest pads and the tape's
salts, both over the pads code's `n` positions, and each inner proof opens its commitment at the queried positions of
one last history `l'` whose last round is the inner proof's query round, they open the same columns and salts. -/
theorem padsAt_eqZ (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) (hA : (tabZk z.table t).Admits (czZk s t z.table c)) (r : Fin 2)
    {icC icP : FlockComplete.InnerCommit} {ipC ipP : _root_.Flock.Zk.InnerProof} {l' : Array Hash.Msg}
    (hslot : l'.size - 1 = repAt s r.val + ligOff s t (Claims.ZKMal.Masked.innerOff 3))
    (hCch : icC.ch = (Array.range (Composed.padNOf z.table t)).map ((srcZk s t z c w cell 0).rep r.val).ch)
    (hCcm : icC.cm = (Array.range (Composed.padNOf z.table t)).map ((srcZk s t z c w cell 0).rep r.val).cm)
    (hCsl : icC.salts = (Array.range (Composed.padNOf z.table t)).map ((srcZk s t z c w cell 0).rep r.val).padSalt)
    (hPch : icP.ch = (Array.range (Composed.padNOf z.table t)).map
      (_root_.Flock.Zk.codeAt ((padsZ t z cell r.val).h ++ (padsZ t z cell r.val).padH)))
    (hPcm : icP.cm = (Array.range (Composed.padNOf z.table t)).map
      (_root_.Flock.Zk.codeAt ((padsZ t z cell r.val).mu ++ (padsZ t z cell r.val).padMu)))
    (hPsl : icP.salts = (Array.range (Composed.padNOf z.table t)).map
      fun j => FlockComplete.fitBytes 192 ((maskTape cell).innerSalt 0 r.val j))
    (hC : FlockComplete.PadsAt (liveCoin s c.2) icC ipC l') (hP : FlockComplete.PadsAt (liveCoin s c.2) icP ipP l') :
    ipC.opened = ipP.opened ∧ ipC.salts = ipP.salts := by
  set N := Composed.padNOf z.table t with hN
  have hpos : 0 < N := lt_of_lt_of_le (by decide) (padN_boundsZ z).1
  have hsC : icC.ch.size = N := by rw [hCch, Array.size_map, Array.size_range]
  have hsP : icP.ch.size = N := by rw [hPch, Array.size_map, Array.size_range]
  obtain ⟨hC1, hC2⟩ := hC
  obtain ⟨hP1, hP2⟩ := hP
  rw [hsC] at hC1 hC2
  rw [hsP] at hP1 hP2
  have key : ∀ j ∈ FlockComplete.padQs (liveCoin s c.2) l' N,
      icC.ch[j]! = icP.ch[j]! ∧ icC.cm[j]! = icP.cm[j]! ∧ icC.salts[j]! = icP.salts[j]! := by
    intro j hj
    simp only [FlockComplete.padQs, Array.map_map, Array.mem_map, Array.mem_range, Function.comp_apply] at hj
    obtain ⟨e, he, hj⟩ := hj
    rw [hslot] at hj
    have hjN : j < N := hj ▸ Nat.mod_lt _ hpos
    obtain ⟨a, ha⟩ := padQZk_opened z c r he
    rw [hj] at ha
    obtain ⟨s1, s2, s3⟩ := srcZk_pads z c w cell hA r a
    rw [ha] at s1 s2 s3
    refine ⟨?_, ?_, ?_⟩
    · rw [hCch, hPch, FlockSoundness.Refine.getElem!_range_map _ hjN, FlockSoundness.Refine.getElem!_range_map _ hjN,
        s1]
    · rw [hCcm, hPcm, FlockSoundness.Refine.getElem!_range_map _ hjN, FlockSoundness.Refine.getElem!_range_map _ hjN,
        s2]
    · rw [hCsl, hPsl, FlockSoundness.Refine.getElem!_range_map _ hjN, FlockSoundness.Refine.getElem!_range_map _ hjN,
        s3]
  rw [hC1, hC2, hP1, hP2]
  refine ⟨Array.map_congr_left fun j hj => ?_, Array.map_congr_left fun j hj => (key j hj).2.2⟩
  obtain ⟨h1, h2, -⟩ := key j hj
  rw [h1, h2]

/-! ## `OpenedPadsZ` and `RepPadsZ` -/

/-- **`OpenedPadsZ`** (`padQZk_opened`; the pads tree's width `padsNZ` is the pads code's length, `padNOf_layZ`). -/
theorem openedPadsZ (z : ZkHidden.ZkTab t) : OpenedPadsZ s t z := fun _ c r _ he => by
  have h := padQZk_opened z c r he
  rwa [padNOf_layZ] at h

/- A copy of `Masked/Final/L0.lean`'s `piopZk_roundsZ`, which this file may not import; delete when it moves to
`Masked/Final.lean`. -/

/-- **A repetition's PIOP takes `piopRoundsZk` rounds** at the statement's extra claims. -/
theorem piopZk_rounds_padsZ (z : ZkHidden.ZkTab t) {ω : Live s} {extras : Array _root_.Flock.Claim}
    (he : (stZ t).extra (ptsLZ s ω) = .ok extras) :
    FlockComplete.piopZk (stZ t) extras = FlockComplete.piopRoundsZk s.spec t := by
  obtain ⟨h25, -, -, -, -, -, -, -, -⟩ := ZkExec.zk_schedule_seams _ _ _ _ z.hz
  have hk6 := z.wf.1.hk6
  rw [stZ_setup] at he ⊢
  have hx : extras.size = t.regions.size * (ptsLZ s ω).size := FlockDeploy.extraClaims_size he
  have hp : (ptsLZ s ω).size = s.spec.points := by simp [ptsLZ]
  exact FlockComplete.ZkTables.piopZk_ofCircuit (by omega) (by omega) (by rw [hx, hp, Nat.mul_comm])

set_option maxHeartbeats 1000000 in
/-- **`RepPadsZ`** (the deployed `repOpenRest_pads`, at our table): with no refusal seen the model admits Core's coins
(`admitsZ_of`); both repetitions open their pads commitment at the queried positions of their last history
(`repCut_padsAt`, `repPZk_padsAt`), whose last round is the inner proof's query round (`repPZk_exact`, the PIOP's
`piopRoundsZk` rounds); `fillPZ`'s columns and salts are the source's and the honest commitment's are the honest pads'
codes and the tape's salts (`innerCommitP_rows`, `innerCommitP_salts`), both over `padNOf` positions, so
`padsAt_eqZ`. -/
theorem repPadsZ (z : ZkHidden.ZkTab t) : RepPadsZ s t z := by
  intro w c cell r dom cm0 extras ic l hC p q tr l' hp hq _
  obtain ⟨hc, hw, hn, hr, -, hic, hex, hl⟩ := hC
  have hA := admitsZ_of hc z c hn
  unfold repCZ at hp
  unfold repHZ at hq
  have hPC := FlockComplete.repCut_padsAt (liveCoin s c.2) (answerCounts s).length _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ hp
  have hPP := FlockComplete.repPZk_padsAt (liveCoin s c.2) (answerCounts s).length _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _
    _ _ _ _ _ _ _ hq
  obtain ⟨-, -, hsm, hk0, -, ⟨hn7, hL2, -⟩, hlv, -, -⟩ := ZkExec.zk_schedule_seams _ _ _ _ z.hz
  obtain ⟨hm, -⟩ := srcPiopZ z hc w hw c cell (answerCounts s).length hn ⟨r, hr⟩ extras hex
  have hnz : z.sch.n ≠ 0 := by have := stZ_m t; rw [hn7, hsm]; omega
  obtain ⟨hl3, -, -, -⟩ := FlockComplete.repPZk_exact (hm := hm) (hn := hnz) (hk0 := hk0) (hL := hL2)
    (hq := fun i hi => (hlv i hi).q_ne_zero)
    (h := Claims.ZKMal.Masked.FinRep.repPZk_cut (coin := liveCoin s c.2) (n := (answerCounts s).length)
      (fun _ => rfl) _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ (_root_.Flock.Transcript.init #[] dom) l _ l' hq)
  have hslot : l'.size - 1 = repAt s r + ligOff s t (Claims.ZKMal.Masked.innerOff 3) := by
    rw [hl3, hl, piopZk_rounds_padsZ z hex]
    unfold ligOff Claims.ZKMal.Masked.innerOff
    rw [z.hz]
    dsimp only
    omega
  have hpH : ((padsZ t z cell r).h ++ (padsZ t z cell r).padH).size = (layZ t z).len + _root_.Flock.Zk.K_PAD := by
    rw [Array.size_append, FlockComplete.padsOf_size]
    simp [FlockComplete.padsOf]
  obtain ⟨hch, hcm⟩ := FlockComplete.Replay.innerCommitP_rows hic
  have hsl := FlockComplete.innerCommitP_salts hic
  rw [hpH, ← padNOf_layZ] at hch hcm hsl
  exact padsAt_eqZ z c w cell hA ⟨r, hr⟩ hslot (by rw [padNOf_layZ]; rfl) (by rw [padNOf_layZ]; rfl)
    (by rw [padNOf_layZ]; rfl) hch hcm hsl hPC hPP

end FlockArgument.Masked
