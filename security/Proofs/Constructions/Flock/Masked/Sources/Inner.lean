import Proofs.Constructions.Flock.Masked.Sources.Reads
import Proofs.Constructions.Flock.Masked.Sources.Piop
import Proofs.Flock.Claims.ZK.InnerBatched
import Proofs.Flock.Claims.ZK.InnerLeaf
import Proofs.Flock.Claims.ZK.InnerTauLig

/-!
# The inner proof's values in the source

`srcInnerZ`: wherever a run reaches repetition `r`'s inner proof with no refusal seen, the source holds the honest inner
proof's values: the triple's openings, the batched constraint, `τ` and its commitment, and `Y`.
-/

namespace FlockArgument.Masked

open Verity Verity.Flock Verity.Flock.Argument FlockArgument FlockDeploy
open FlockSoundness FlockSoundness.Discharge FlockSoundness.Discharge.Composed FlockSoundness.Discharge.ZkEveryCoin
open FlockSoundness.Refine FlockSoundness.Model FlockSoundness.Discharge.ZkSession
open Rounds (Message History)

local notation "𝔽" => FlockLevel3.GF128

set_option synthInstance.maxSize 100000
set_option synthInstance.maxHeartbeats 1000000 -- instance search over the view's and the randomness's product types

variable {s : Setting} {t : _root_.Flock.Stmt}

/-- A run of the shared phases that returns, begun at the repetition's first round, ends at the round `czZk` reads `ζ`
at. -/
theorem innerPreZ_slot (z : ZkHidden.ZkTab t) {c : Message × Live s} {w : Claims.Flock.Wit}
    {cell : Claims.ZKMal.Masked.ExeCell} {n r : ℕ} {dom : ByteArray} {cm : FlockComplete.Commit}
    {extras : Array _root_.Flock.Claim} (he : (stZ t).extra (ptsLZ s c.2) = .ok extras)
    {ic : FlockComplete.InnerCommit} {l : Array Hash.Msg} (hl : l.size = repAt s r) {o t' l'}
    (ho : (innerPreZ s z c w cell n r dom cm extras ic).go l = (.ok (o, t'), l')) :
    l'.size = repAt s r + ligOff s t (Claims.ZKMal.Masked.innerOff 0) := by
  unfold innerPreZ at ho
  rw [stZ_setup] at ho
  rw [Claims.ZKMal.Masked.innerPre_count z (resp := liveAnswers s c.2) (fun _ => rfl) (extras_size he) ho, hl]
  unfold ligOff
  rw [z.hz]

/-- The honest pads of `maskTape cell` are the deployed tape's at the constant cell. -/
theorem padsZ_eq (z : ZkHidden.ZkTab t) (cell : Claims.ZKMal.Masked.ExeCell) (r : ℕ) :
    padsZ t z cell r = Claims.ZKMal.Masked.padsAt z (fun _ => cell) 0 r := by
  unfold padsZ
  rw [layZ_eq]
  rfl

/-- The pad layout's length at the model's sizes. -/
theorem layZ_len (z : ZkHidden.ZkTab t) : (layZ t z).len = (tabZk z.table t).z.nE + 4 := by
  rw [layZ_eq]
  show (Composed.layOf z.table t).len = (Composed.layOf z.table t).len - 4 + 4
  simp only [_root_.Flock.Zk.PadLayout.len, _root_.Flock.Zk.PadLayout.tw]
  omega

/-- The source's triple openings and `τ` commitment are the view's at every coin: a cut keeps them. -/
theorem srcZk_inner (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) (r : Fin 2) :
    ((srcZk s t z c w cell 0).rep r.val).rhoIn = FlockLevel3.GF128.val ((vZk s t z c w cell).inner r).1 ∧
      ((srcZk s t z c w cell 0).rep r.val).sigmaIn = FlockLevel3.GF128.val ((vZk s t z c w cell).inner r).2 ∧
      ((srcZk s t z c w cell 0).rep r.val).tauCom = (vZk s t z c w cell).tauCom r := by
  unfold srcZk oZk outExe
  split_ifs <;>
    simp only [srcOf, tabSrcViewC, tabSrcCutC, ↓reduceIte, r.isLt, ↓reduceDIte] <;> exact ⟨rfl, rfl, rfl⟩

/-- The triple's openings in the source are the session's at the honest pads. -/
theorem srcZk_triple (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) (r : Fin 2) :
    ((srcZk s t z c w cell 0).rep r.val).rhoIn =
        FlockComplete.Replay.InZ.rho (layZ t z) (padsZ t z cell r.val)
          (FlockComplete.SimInner.cutCoins (liveCoin s c.2) (repAt s r.val + ligOff s t (Claims.ZKMal.Masked.innerOff 0))) ∧
      ((srcZk s t z c w cell 0).rep r.val).sigmaIn =
        FlockComplete.Replay.InZ.sigma (layZ t z) (padsZ t z cell r.val) := by
  obtain ⟨h1, h2, -⟩ := srcZk_inner z c w cell r
  rw [h1, h2, padsZ_eq, layZ_eq]
  exact Claims.ZKMal.Masked.inner_open z (fun _ => cell) (by decide) r (czZk s t z.table c) rfl

/-- The source's `Y` is the view's, at an admitted coin and at a refused one where the cut sent repetition `r`'s `Y`. -/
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

/-- The source's `Y` is the session's at the honest pads, once `β`'s round is answered before a round with no refusal
seen. -/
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
  rw [padsZ_eq]
  refine Claims.ZKMal.Masked.inner_y z (fun _ => cell) (by decide) r (czZk s t z.table c) ?_
  show _ = repCoin s c.2 r.val ((betaOff s t).getD 0) 0
  rw [betaOff_eq z.hz, h2]
  rfl

section Batched

/-- The masked table and a satisfying witness's trace are a table of the deployed completeness. -/
theorem tableM_of_ctx (hc : CtxZ s t) (z : ZkHidden.ZkTab t) {w : Claims.Flock.Wit} (hw : Traced t w) :
    FlockComplete.ZkTables.TableM t (FlockComplete.traceOf t w.hid.toArray 0) :=
  have ⟨h25, h35, _⟩ := ZkExec.zk_schedule_seams _ _ _ _ z.hz
  have ⟨p, hp, hR⟩ := relS_of_traced (Plan.zkIn s) (matrices_ctx hc) hw
  ⟨h25, h35, merkleZ hc, p, w, hp, hR, rfl,
    ⟨hc.wf.1, hc.wf.2, matrices_ctx hc⟩, slots_ctx hc⟩

/-- The batched constraint holds at the honest pads, wherever the shared phases reach repetition `r`'s inner proof
before a round past its batching coins with no refusal seen. -/
theorem srcZ_batched (hc : CtxZ s t) (z : ZkHidden.ZkTab t) {w : Claims.Flock.Wit} (hw : Traced t w)
    (c : Message × Live s) (cell : Claims.ZKMal.Masked.ExeCell) {n : ℕ} (hn : ¬ RefBeforeZ s t c.2 n) (r : Fin 2)
    {dom : ByteArray} {cm0 : FlockComplete.Commit} {ic : FlockComplete.InnerCommit} {extras : Array _root_.Flock.Claim}
    (he : (stZ t).extra (ptsLZ s c.2) = .ok extras) {l : Array Hash.Msg} (hl : l.size = repAt s r.val)
    {o t' l'} (ho : (innerPreZ s z c w cell n r.val dom cm0 extras ic).go l = (.ok (o, t'), l'))
    (hlt : l'.size + 1 < n) :
    ((FlockComplete.Replay.InZ.lin (layZ t z) (padsZ t z cell r.val) o.2.2.2
        (FlockComplete.SimInner.cutCoins (liveCoin s c.2) l'.size)).c +
      _root_.Flock.dot (FlockComplete.Replay.InZ.lin (layZ t z) (padsZ t z cell r.val) o.2.2.2
        (FlockComplete.SimInner.cutCoins (liveCoin s c.2) l'.size)).a (padsZ t z cell r.val).h).isZero = true := by
  have hslot := innerPreZ_slot z he hl ho
  unfold innerPreZ at ho
  have hrun := FlockComplete.SimInner.innerPre_ok (liveCoin s c.2) n (liveAnswers s c.2) (fun _ => rfl)
    Claims.ZKMal.Masked.hsE _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ ho
  have hlay : layZ t z = _root_.Flock.Zk.PadLayout.new (_root_.Flock.Setup.ofCircuit t).m
      (_root_.Flock.Setup.ofCircuit t).kLog z.sch.k0 := by rw [layZ, stZ_setup]
  unfold padsZ at hrun ⊢
  rw [hlay] at hrun ⊢
  rw [stZ_setup] at hrun he
  rw [trZ_eq] at hrun
  have hM := tableM_of_ctx hc z (traced_ctx hc hw cell)
  have hpts : ∀ a ∈ ptsLZ s c.2, a.size = t.mPts := by
    intro a ha
    obtain ⟨q, -, rfl⟩ := Array.mem_map.1 ha
    simp only [Array.size_map, Array.size_range]
    rw [hc.spec_eq]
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

/-- The source's `τ` commitment is the view's `τ` committed through SHA-512 under the honest pads' `τ` salt. -/
theorem srcZk_tauLeaf (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) (r : Fin 2) :
    ((srcZk s t z c w cell 0).rep r.val).tauCom = FlockComplete.Replay.InZ.tcOf _root_.Flock.Sha512.hash
      (FlockLevel3.GF128.val ((vZk s t z c w cell).tau r)) (padsZ t z cell r.val).tauSalt := by
  rw [(srcZk_inner z c w cell r).2.2]
  have hy : ZkView.saltBytes ((vZk s t z c w cell).ytau r) = (padsZ t z cell r.val).tauSalt :=
    Claims.ZKMal.Masked.ytau_padsOf (fun _ => cell) (by decide) r (layZ t z)
  rw [← hy]
  show ZkView.leafT ((vZk s t z c w cell).tau r) ((vZk s t z c w cell).ytau r) = _
  rfl

section TauVal

open FlockSoundness.ZK

/-- Repetition `r`'s ten constraint rows on the model's view. -/
noncomputable abbrev rowsZ (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) (c : Message × Live s)
    (w : Claims.Flock.Wit) (cell : Claims.ZKMal.Masked.ExeCell) (r : Fin 2) :
    Fin (7 + 3) → ZkSession.Lin 𝔽 ((tabZk z.table t).z.nE + 4) :=
  Composed.rowsOf z.table t (czZk s t z.table c) r ((vZk s t z c w cell).pre.2.1 r) (vZk s t z c w cell).pre.1
    ((vZk s t z c w cell).pre.2.2.2.2.2 r).1 ((vZk s t z c w cell).pre.2.2.2.2.1 r)

/-- Repetition `r`'s `μ` by pad, at the cell. -/
noncomputable abbrev muZ (z : ZkHidden.ZkTab t) (cell : Claims.ZKMal.Masked.ExeCell) (r : Fin 2) :
    PadIdx (tabZk z.table t).z.nE → 𝔽 :=
  fun i => cell.1.2.2.2.2.2.1 r (Claims.ZKMal.Masked.padEmb' (Claims.ZKMal.Masked.fits_zkTab Claims.ZKMal.Masked.PE z) i)

/-- The view's `τ` is `λ`'s batch against `μ`. -/
theorem viewTauZ_eq (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) (r : Fin 2) :
    fOf (FlockLevel3.GF128.val ((vZk s t z c w cell).tau r)) =
      ∑ i, ZkSession.batchCoef (Composed.innerGamma z.table t (czZk s t z.table c) r) (rowsZ s t z c w cell r)
        (Composed.padEquiv _ i) * muZ z cell r i :=
  rfl

/-- The batching coins are `czZk`'s, at the round after the inner proof's first. -/
theorem gammaZ (z : ZkHidden.ZkTab t) (c : Message × Live s) (r : Fin 2) (k : Fin (7 + 3)) :
    fOf ((FlockComplete.SimInner.cutCoins (liveCoin s c.2)
        (repAt s r.val + ligOff s t (Claims.ZKMal.Masked.innerOff 0))).cg k.val) =
      Composed.innerGamma z.table t (czZk s t z.table c) r k := by
  have h1 : ligOff s t (Claims.ZKMal.Masked.innerOff 1) = ligOff s t (Claims.ZKMal.Masked.innerOff 0) + 1 := by
    unfold ligOff Claims.ZKMal.Masked.innerOff; rw [z.hz]; dsimp only; omega
  show fOf (liveCoin s c.2 (repAt s r.val + ligOff s t (Claims.ZKMal.Masked.innerOff 0) + 1) k.val) =
    fOf (liveCoin s c.2 (repAt s r.val + ligOff s t (Claims.ZKMal.Masked.innerOff 1)) k.val)
  rw [h1, Nat.add_assoc]

/-- The honest pads' `μ` by layout index is the cell's by pad. -/
theorem muZ_eq (z : ZkHidden.ZkTab t) (cell : Claims.ZKMal.Masked.ExeCell) (r : Fin 2)
    (i : PadIdx (tabZk z.table t).z.nE) :
    fOf (padsZ t z cell r.val).mu[(Composed.padEquiv _ i).val]! = muZ z cell r i :=
  Claims.ZKMal.Masked.mu_padsOf z (fun _ => cell) (by decide) r (layZ_len z) i

/-- The triple's three rows are the last three of `rowsZ`. -/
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
  rw [layZ_eq] at hρ hσ ⊢
  have hε : fOf ((FlockComplete.SimInner.cutCoins (liveCoin s c.2)
      (repAt s r.val + ligOff s t (Claims.ZKMal.Masked.innerOff 0))).ce 0) =
      Composed.innerEps z.table t (czZk s t z.table c) r := rfl
  refine Claims.ZKMal.Masked.triple_rowsOf (nE := (tabZk z.table t).z.nE) z.table t (czZk s t z.table c) r
    ((vZk s t z c w cell).pre.2.1 r) (vZk s t z c w cell).pre.1 ((vZk s t z c w cell).pre.2.2.2.2.2 r).1
    ((vZk s t z c w cell).pre.2.2.2.2.1 r) ?_ hε hρ hσ q i
  have h := layZ_len z
  rw [layZ_eq] at h
  exact Nat.add_right_cancel (show (Composed.layOf z.table t).hab + 4 = _ + 4 from h)

/-- `czZk` reads repetition `r`'s PIOP coins from its first round on. -/
theorem piopReads_czZk (z : ZkHidden.ZkTab t) (c : Message × Live s) (r : Fin 2) :
    Claims.ZKMal.Masked.PiopReads z.table t (czZk s t z.table c) r (liveCoin s c.2) (repAt s r.val) where
  z := rfl
  outer := rF_czZk z c r
  rho := rhoF_outZ z c r default
  alpha := rfl
  beta := rfl
  ts := tsF_lcZ z c r
  rPrime := rfl

/-- `czZk` reads repetition `r`'s level-0 lane coins after its PIOP rounds. -/
theorem l0Reads_czZk (z : ZkHidden.ZkTab t) (c : Message × Live s) (r : Fin 2) :
    Claims.ZKMal.Masked.L0Reads z.table t (czZk s t z.table c) r (liveCoin s c.2)
      (repAt s r.val + FlockComplete.piopRoundsZk s.spec t) := by
  have hlo : ∀ f : _root_.Flock.Schedule → ℕ, repAt s r.val + ligOff s t f =
      repAt s r.val + FlockComplete.piopRoundsZk s.spec t + f z.sch := by
    intro f
    unfold ligOff
    rw [z.hz, Nat.add_assoc]
  refine ⟨fun i => ?_, fun i => ?_, ?_⟩
  · show liveCoin s c.2 (repAt s r.val + ligOff s t fun _ => 1) 0 = _
    rw [hlo]
  · show coreK s c.2 (repAt s r.val + ligOff s t fun _ => 2 + i.val) = _
    rw [hlo]
    rfl
  · show (coreK s c.2 (repAt s r.val + (rhoOff s t).getD 0),
      coreK s c.2 (repAt s r.val + (rhoOff s t).getD 0 + 1)) = _
    rw [rhoOff_eq z.hz]
    simp only [Option.getD_some]
    rw [hlo]
    rfl

/-- The view's masked message `k` of repetition `r` is the source's. -/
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

variable (hc : CtxZ s t) {z : ZkHidden.ZkTab t}
  (c : Message × Live s) (w : Claims.Flock.Wit) (cell : Claims.ZKMal.Masked.ExeCell) (r : Fin 2)

include hc

/-- Rows `0`–`4`: the constraints the shared phases hand the inner proof begin with the replay's three and the two
ring-switch rows, which are the first five of `rowsZ`. -/
theorem tauRepZ {n : ℕ} {dom : ByteArray} {cm0 : FlockComplete.Commit} {ic : FlockComplete.InnerCommit}
    {extras : Array _root_.Flock.Claim} {l : Array Hash.Msg}
    (hl : l.size = repAt s r.val)
    {o t' l'} (ho : (innerPreZ s z c w cell n r.val dom cm0 extras ic).go l = (.ok (o, t'), l')) :
    5 ≤ o.2.2.2.size ∧ ∀ (k : ℕ) (hk : k < 5), (o.2.2.2[k]!).2.a.size = (layZ t z).len ∧
      ∀ i : Fin ((tabZk z.table t).z.nE + 4),
        fOf (o.2.2.2[k]!).2.a[i.val]! = (rowsZ s t z c w cell r ⟨k, by omega⟩).coef i := by
  unfold innerPreZ at ho
  rw [stZ_setup] at ho
  have R := piopReadZ hc z c w cell r
  have hr := rF_czZk z c r
  have hls := lcReadsZ z c r
  have hV := viewMaskedZ z c w cell r
  rw [layZ_eq]
  exact Claims.ZKMal.Masked.tauRep_any z (merkleZ hc) (resp := liveAnswers s c.2) (fun _ => rfl) hl ho
    (piopReads_czZk z c r) (vZk s t z c w cell).pre.1 ((vZk s t z c w cell).pre.2.2.2.2.2 r).1
    ((vZk s t z c w cell).pre.2.2.2.2.1 r)
    (Claims.ZKMal.Masked.zc_any z.table t hV (fun _ hi => R.r1ab hr hi) (fun _ hi => R.r1c hr hi)
      (fun _ hi => R.ml hr hi Nat.zero_lt_two) (fun _ hi => R.ml hr hi Nat.one_lt_two) R.fa R.fb (R.fc hr))
    (fun _ hfold => Claims.ZKMal.Masked.lcRounds_any z.table t hV (fun _ hi => R.lc hls hfold hi Nat.zero_lt_two)
      fun _ hi => R.lc hls hfold hi Nat.one_lt_two)
    (Claims.ZKMal.Masked.zp_any z.table t hV fun _ hi => R.zp hls hi)

/-- Rows `5`–`6`: the shared phases hand the inner proof seven constraints, the last two level 0's lane rows, which are
rows `5` and `6` of `rowsZ`. -/
theorem tauLigZ {n : ℕ} {dom : ByteArray} {cm0 : FlockComplete.Commit} {ic : FlockComplete.InnerCommit}
    {extras : Array _root_.Flock.Claim} (he : (stZ t).extra (ptsLZ s c.2) = .ok extras) {l : Array Hash.Msg}
    (hl : l.size = repAt s r.val)
    {o t' l'} (ho : (innerPreZ s z c w cell n r.val dom cm0 extras ic).go l = (.ok (o, t'), l')) :
    o.2.2.2.size = 7 ∧ ∀ (k : ℕ) (hk : 5 ≤ k ∧ k < 7), (o.2.2.2[k]!).2.a.size = (layZ t z).len ∧
      ∀ i : Fin ((tabZk z.table t).z.nE + 4),
        fOf (o.2.2.2[k]!).2.a[i.val]! = (rowsZ s t z c w cell r ⟨k, by omega⟩).coef i := by
  unfold innerPreZ at ho
  rw [stZ_setup] at ho
  have hlen := layZ_len z
  rw [layZ_eq] at hlen ⊢
  exact Claims.ZKMal.Masked.tauLig_any z (merkleZ hc) (resp := liveAnswers s c.2) (fun _ => rfl) (extras_size he) hl ho
    (l0Reads_czZk z c r) hlen ((vZk s t z c w cell).pre.2.1 r) (vZk s t z c w cell).pre.1
    ((vZk s t z c w cell).pre.2.2.2.2.2 r).1 ((vZk s t z c w cell).pre.2.2.2.2.1 r)

end Rows

/-- Wherever the shared phases reach repetition `r`'s inner proof, the session's `τ` at the honest pads and Core's coins is
the view's. -/
theorem srcTauValZ (hc : CtxZ s t) (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) (r : Fin 2) {n : ℕ} {dom : ByteArray} {cm0 : FlockComplete.Commit}
    {ic : FlockComplete.InnerCommit} {extras : Array _root_.Flock.Claim}
    (he : (stZ t).extra (ptsLZ s c.2) = .ok extras) {l : Array Hash.Msg} (hl : l.size = repAt s r.val)
    {o t' l'} (ho : (innerPreZ s z c w cell n r.val dom cm0 extras ic).go l = (.ok (o, t'), l')) :
    FlockComplete.Replay.InZ.tau (layZ t z) (padsZ t z cell r.val) o.2.2.2
        (FlockComplete.SimInner.cutCoins (liveCoin s c.2) l'.size) =
      FlockLevel3.GF128.val ((vZk s t z c w cell).tau r) := by
  have hslot := innerPreZ_slot z he hl ho
  obtain ⟨-, hR5⟩ := tauRepZ hc c w cell r hl ho
  obtain ⟨hsz, hL7⟩ := tauLigZ hc c w cell r he hl ho
  have hrow : ∀ k (hk : k < 7), (o.2.2.2[k]!).2.a.size = (layZ t z).len ∧ ∀ i : Fin ((tabZk z.table t).z.nE + 4),
      fOf (o.2.2.2[k]!).2.a[i.val]! = (rowsZ s t z c w cell r ⟨k, by omega⟩).coef i :=
    fun k hk => if h5 : k < 5 then hR5 k h5 else hL7 k ⟨by omega, hk⟩
  apply fOf_injective
  rw [viewTauZ_eq, hslot]
  exact Claims.ZKMal.Masked.tau_of_cons (layZ t z) (padsZ t z cell r.val) o.2.2.2 _ _ (rowsZ s t z c w cell r)
    (muZ z cell r) (layZ_len z) hsz hrow (tripleZ z c w cell r) (gammaZ z c r) (muZ_eq z cell r)

end TauVal

/-- Before a round with no refusal seen, wherever a run reaches repetition `r`'s inner proof, the source holds the
honest inner proof's values, each where its round is answered. -/
theorem srcInnerZ (hc : CtxZ s t) (z : ZkHidden.ZkTab t) (c : Message × Live s) {w : Claims.Flock.Wit}
    (hw : Traced t w) (cell : Claims.ZKMal.Masked.ExeCell) {n : ℕ} (hn : ¬ RefBeforeZ s t c.2 n) (r : Fin 2)
    {dom : ByteArray} {cm0 : FlockComplete.Commit} {ic : FlockComplete.InnerCommit} {extras : Array _root_.Flock.Claim}
    (he : (stZ t).extra (ptsLZ s c.2) = .ok extras) {l : Array Hash.Msg} (hl : l.size = repAt s r.val)
    {o t' l'} (ho : (innerPreZ s z c w cell n r.val dom cm0 extras ic).go l = (.ok (o, t'), l')) :
    FlockComplete.SimInner.InnerSrc (liveCoin s c.2) n _root_.Flock.Sha512.hash (layZ t z) (padsZ t z cell r.val)
      o.2.2.2 ((srcZk s t z c w cell 0).rep r.val) l'.size := by
  have hslot := innerPreZ_slot z he hl ho
  refine ⟨fun _ => ?_, fun hlt => srcZ_batched hc z hw c cell hn r he hl ho hlt, fun _ => ?_, fun hlt _ => ?_⟩
  · rw [hslot]
    exact srcZk_triple z c w cell r
  · rw [srcZk_tauLeaf, srcTauValZ hc z c w cell r he hl ho]
  · rw [hslot]
    exact srcZk_Y hc z c w cell r hn (by rw [← hslot]; omega)

end FlockArgument.Masked
