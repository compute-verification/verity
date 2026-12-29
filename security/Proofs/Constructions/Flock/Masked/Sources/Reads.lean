import Proofs.Constructions.Flock.Masked.Sources.Model
import Proofs.Constructions.Flock.Masked.Accepts
import Proofs.Flock.Claims.ZK.PiopSrcSv

/-!
# The model's coins and tables read Core's coins and the honest trace

What the source-value statements read of the table model at Core's coins and the window's cell: the source's masked
value is the clear value plus the honest pad (`srcZk_masked_pad`), the model's zerocheck and lincheck coins are Core's,
and its tables are the honest trace's bits (`trZ_bits`).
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

/-- The model's view at the model witness and the cell's reading. -/
noncomputable abbrev vZk (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) (c : Message × Live s)
    (w : Claims.Flock.Wit) (cell : Claims.ZKMal.Masked.ExeCell) : ((tabZk z.table t).T (czZk s t z.table c)).tab.View :=
  ((tabZk z.table t).T (czZk s t z.table c)).viewExe (witZk z.table t w) (cellRandZk z c cell).1
    (cellRandZk z c cell).2

/-- At an admitted coin the source is the view's. -/
theorem srcZk_view (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) (hA : (tabZk z.table t).Admits (czZk s t z.table c)) :
    srcZk s t z c w cell = tabSrcViewC z.table t (czZk s t z.table c) (vZk s t z c w cell) := by
  unfold srcZk oZk outExe
  rw [ite_eq_left_of_eq_true _ _ (eq_true hA)]
  rfl

/-- The source's masked value at an index `k < n_E` is the view's, at an admitted coin vector and at a refused one. -/
theorem srcZk_masked (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) (r : Fin 2) {k : ℕ}
    (hk : k < ((tabZk z.table t).T (czZk s t z.table c)).tab.nE) :
    ((srcZk s t z c w cell 0).rep r.val).masked k = FlockLevel3.GF128.val ((vZk s t z c w cell).masked r ⟨k, hk⟩) := by
  unfold srcZk oZk outExe
  split
  · simp only [srcOf, tabSrcViewC, ↓reduceIte, r.isLt, ↓reduceDIte, tabSrcCutC, repSrcC, hk]
    rfl
  · simp only [srcOf, tabSrcCutC, ↓reduceIte, r.isLt, ↓reduceDIte, repSrcC, hk]
    rfl

/-- The table the model's view masks: `w`'s share with the reading's mask words. -/
noncomputable abbrev zwZ (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) (c : Message × Live s)
    (w : Claims.Flock.Wit) (cell : Claims.ZKMal.Masked.ExeCell) : Witness (tabZk z.table t).S.m :=
  Composed.zWith t (witZk z.table t w) (cellRandZk z c cell).1.1

/-- Repetition `r`'s zerocheck coins at Core's coins, from its first round. -/
noncomputable abbrev zcZ (s : Setting) (c : Message × Live s) (r : Fin 2) : FlockComplete.Replay.Zc.Challenges :=
  FlockComplete.zcCoins (liveCoin s c.2) (repAt s r.val)

/-- Repetition `r`'s lincheck coins at Core's coins, after the zerocheck's `3 + (m − 6)`. -/
noncomputable abbrev lcZ (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) (c : Message × Live s) (r : Fin 2) :
    FlockComplete.Replay.Lc.Challenges :=
  FlockComplete.lcCoins (liveCoin s c.2) (repAt s r.val + 3 + (z.table.S.m - 6)) (z.table.S.kLog - 6)

/-- The model's zerocheck vector is Core's: the pinned coordinates, then repetition `r`'s second round. -/
theorem rF_czZk (z : ZkHidden.ZkTab t) (c : Message × Live s) (r : Fin 2) :
    Composed.rF z.table t (czZk s t z.table c) r = (zcZ s c r).r z.table.S.m :=
  Claims.ZKMal.Masked.rF_any z _ r (liveCoin s c.2) _ fun _ => rfl

/-- The model's residual coins are Core's, element `0` of repetition `r`'s rounds `3 …`. -/
theorem rhoF_czZk (z : ZkHidden.ZkTab t) (c : Message × Live s) (r : Fin 2) :
    ∀ k < z.table.S.m - 6, (Composed.rhoF z.table t (czZk s t z.table c) r)[k]! = (zcZ s c r).ρ k :=
  Claims.ZKMal.Masked.rhoF_any z _ r (liveCoin s c.2) _ fun _ => rfl

/-- `trZ` is the one-table trace of the masked witness. -/
theorem trZ_eq (t : _root_.Flock.Stmt) (w : Claims.Flock.Wit) (cell : Claims.ZKMal.Masked.ExeCell) :
    trZ t w cell = FlockComplete.traceOf t (maskWZ t w cell).hid.toArray 0 := by
  simp [trZ, FlockComplete.tracesOf]

/-- The setting's placed matrices are the model's. -/
theorem matrices_ctx (hc : CtxZ s t) :
    ∀ a b : Fin (2 ^ t.c.kLog), FlockLevel3.placedA t a b = matA t a.val b.val ∧
      FlockLevel3.placedB t a b = matB t a.val b.val := by
  have S := FlockSoundness.Discharge.Hidden.setupHidden_spec' hc.hidden
  have hC := FlockSoundness.Discharge.Hidden.committed_of_commit S.parse
  have hu := hc.tags.untyped
  have hW := hC.netWidths hu
  have hK := hC.netKinds hu
  obtain ⟨p, sample, -, hT, hcnt, hs⟩ := id hc
  have L := FlockSoundness.Discharge.Hidden.hidden_layout' hu hc.hidden (masked_pinned hT hcnt hs)
  exact fun a b => ⟨FlockSoundness.Discharge.Integrate.placedA_eqW hW hK L S.leaf a b,
    FlockSoundness.Discharge.Integrate.placedB_eqW hW hK L S.leaf a b⟩

/-- The setting's slots fold. -/
theorem slots_ctx (hc : CtxZ s t) : ∀ r ∈ t.c.ranges.toList, FlockComplete.JsonRT.SlotOk t.c r :=
  let ⟨_, h⟩ := FlockSoundness.Discharge.Hidden.parseCommit_check hc.tags.untyped
    (FlockSoundness.Discharge.Hidden.setupHidden_spec' hc.hidden).parse
  FlockComplete.JsonRT.hm_check_kinds h

/-- The model's `A·z`, `B·z` and `z` tables are the bits of the trace of the witness masked from the cell. -/
theorem trZ_bits (hc : CtxZ s t) (z : ZkHidden.ZkTab t) (c : Message × Live s)
    (w : Claims.Flock.Wit) (cell : Claims.ZKMal.Masked.ExeCell) :
    Claims.ZKMal.Masked.BitsOf z (trZ t w cell) (zwZ s t z c w cell) := by
  rw [trZ_eq]
  exact Claims.ZKMal.Masked.trace_bits_any z (matrices_ctx hc) _ (readMaskZ z c cell w).symm

/-- The one table's pad layout is the model's. -/
theorem layZ_eq (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) : layZ t z = Composed.layOf z.table t := by
  rw [layZ, stZ_setup]
  rfl

/-- The source's masked value below `h_ab` is the clear value plus the honest pad. -/
theorem srcZk_masked_pad (z : ZkHidden.ZkTab t) (c : Message × Live s)
    (w : Claims.Flock.Wit) (cell : Claims.ZKMal.Masked.ExeCell) (r : Fin 2) {k : ℕ} (hk : k < (layZ t z).hab) :
    ((srcZk s t z c w cell 0).rep r.val).masked k =
      FlockLevel3.GF128.val (Composed.honestAt z.table t (czZk s t z.table c) r (zwZ s t z c w cell)
        ((cellRandZk z c cell).1.2.1.2.1 r) k) + (padsZ t z cell r.val).h[k]! := by
  have hlay : layZ t z = _root_.Flock.Zk.PadLayout.new t.m t.c.kLog z.sch.k0 := layZ_eq t z
  have hE : ((tabZk z.table t).T (czZk s t z.table c)).tab.nE = (layZ t z).hab := by
    rw [hlay]
    show (_root_.Flock.Zk.PadLayout.new t.m t.c.kLog z.sch.k0).len - 4 = _
    simp only [_root_.Flock.Zk.PadLayout.len, _root_.Flock.Zk.PadLayout.tw]
    omega
  have hk' : k < ((tabZk z.table t).T (czZk s t z.table c)).tab.nE := by rw [hE]; exact hk
  rw [srcZk_masked z c w cell r hk', Claims.ZKMal.Masked.padsOf_lt_hab _ _ _ _ hk]
  show FlockLevel3.GF128.val (Composed.honestAt z.table t (czZk s t z.table c) r (zwZ s t z c w cell)
    ((cellRandZk z c cell).1.2.1.2.1 r) k + ((cellRandZk z c cell).1.2.2.1 r).1 ⟨k, hk'⟩) = _
  rw [FlockLevel3.val_add, readPadsZ z c cell r ⟨k, hk'⟩]
  rfl

/-- The model's residual coins are the zerocheck's output `ρ` at Core's coins. -/
theorem rhoF_outZ (z : ZkHidden.ZkTab t) (c : Message × Live s) (r : Fin 2) (tr : FlockComplete.Trace) :
    Composed.rhoF z.table t (czZk s t z.table c) r =
      (FlockComplete.Replay.Zc.out z.table.S.m (zcZ s c r) tr).rho :=
  Claims.ZKMal.Masked.rhoF_out_any (rhoF_czZk z c r) tr

/-- The model's lincheck coins are Core's. -/
theorem lcReadsZ (z : ZkHidden.ZkTab t) (c : Message × Live s) (r : Fin 2) :
    Claims.ZKMal.Masked.LcReads z (czZk s t z.table c) r (lcZ s t z c r) :=
  Claims.ZKMal.Masked.lcReads_any (liveCoin s c.2) _ rfl rfl fun _ => rfl

/-- The model's round coins are the lincheck's at Core's coins. -/
theorem tsF_lcZ (z : ZkHidden.ZkTab t) (c : Message × Live s) (r : Fin 2) :
    Composed.tsF z.table t (czZk s t z.table c) r =
      FlockComplete.Replay.pushes (lcZ s t z c r).τ (z.table.S.kLog - 6) :=
  (lcReadsZ z c r).τ

/-- The table's extra claims are two per region: claim `i` has `m − 6` coordinates and, past its first, region `i / 2`'s
point at link point `i % 2` of Core's coins. -/
theorem extras_ptZ (hc : CtxZ s t) (z : ZkHidden.ZkTab t) (c : Message × Live s)
    {extras : Array _root_.Flock.Claim} (he : t.extraClaims (ptsLZ s c.2) = .ok extras) :
    extras.size = t.regions.size * 2 ∧ ∀ (i : ℕ) (hi : i < 2 * t.regions.size),
      (extras[i]!).x.size = t.m - 6 ∧ ((extras[i]!).x.extract 1).toList =
        Composed.regionPtOf t ((czZk s t z.table c).rest : Composed.RestOf z.table t).link ⟨i, hi⟩ := by
  have hspec := hc.spec_eq
  exact Claims.ZKMal.Masked.extras_pt_any he (liveCoin s c.2 0) (by rw [hspec]; rfl) (by rw [hspec]; rfl) rfl
    ((czZk s t z.table c).rest : Composed.RestOf z.table t).link fun _ _ => rfl

/-- The table the view masks holds the bits of the honest trace's `z`. -/
theorem zwZ_trace (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) : ∀ a : Fin (2 ^ z.table.S.m),
    zwZ s t z c w cell a = _root_.Flock.Readable.toZ (trZ t w cell).z[a.val]! := fun a => by
  show Composed.zWith t (witZk z.table t w) (cellRandZk z c cell).1.1 a = _
  rw [readMaskZ z c cell w]
  exact zOf_tracesOf (maskWZ t w cell) a

/-- The honest trace's `z` bits are the view's table's. -/
theorem bitsZ_z (hc : CtxZ s t) (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) : ∀ a : Fin (2 ^ z.table.S.m),
    FlockComplete.Replay.Zc.bitF (trZ t w cell).z a.val = ((zwZ s t z c w cell a).val : 𝔽) :=
  Claims.ZKMal.Masked.BitsOf.z_eq (trZ_bits hc z c w cell)

end FlockArgument.Masked
