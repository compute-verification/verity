import Proofs.Flock.Argument.Masked.Complete
import Proofs.Flock.Argument.Masked.Setup
import Proofs.Flock.Soundness.Discharge.ZkEveryCoin.Headline
import Proofs.Flock.Soundness.Discharge.Composed.Setup
import Proofs.Flock.Soundness.CROnly.Hiding
import Proofs.Flock.Claims.ZK.ExeLayout
import Proofs.Flock.Claims.ZK.MaskTape
import Proofs.Flock.Veil

/-!
# Special honest-verifier zero knowledge of the masked argument at Core's run

The masked table model (`Composed.coinedOf P Tz t`, at the table `Masked.setup`'s statement gives,
`maskedTable_of_setup`) is simulated at every coin vector of its own, refused ones included, within `2·|LeafPos|·δ₁`
(`ZkEveryCoin.coin_close_le`: Lemma B where the honest prover goes on, the cut view where it stops). This module reads
that at Core's run.

* `windowZk`: **the honest prover's tape window**, concrete and finite: the 32-byte nonce and one executable cell
  (`Claims.ZKMal.Masked.ExeCell`, each field of the masked tape at its executable index, the mask slot's words among them),
  read as the masked tape by `exeTape` with the cell's mask words (`maskTape`).
* `CoreReading`: **the reading of the model at Core's coins**: the table's coin vector at Core's coins `(first, ω)`
  (`cz`), and the prover's message at each position as a function of the prover's nonce (`Nonce`, sent in the clear at
  position `0`, which the model does not draw) and the table's output there (`msgs`). Neither reads a witness.
* `simZk R w0`: **the simulator**. At Core's coins `c` it draws a uniform nonce and the table simulator's output
  (`ZkEveryCoin.simAll`, on the dummy witness `w0` and uniform simulator randomness and salts), and runs `Masked.protocol s` at `c` against the reply
  function that sends that output read as Core's messages (`replyOf`). It reads the statement, the coins and `w0`, and
  no witness.
* `Realizes R t W hon wit`: **open**, the refinement: on a witness satisfying `t`, at every Core coin vector, the run of
  the honest prover `hon` has, over the window, the law of the run against a uniform nonce and the honest table output
  read the same way, `wit w` the model's witness.
* `shvzk_of_reading`: `Verity.Security.SHVZK` at Core's run for `simZk R w0`, within `2·|LeafPos|·δ₁`, from `Realizes`,
  `CoinedOK` and the region values' publicity; `δ₁` the hm96 gap at the pinned key (`δ₁`, `hm96Hiding_gap`: no
  hypothesis). At a fitted masked session `|LeafPos| = nPreZk t` (`card_leafPos_eq`, the plan's second caveat
  `logLen_eq_d` among its steps), so the error is `εZk t`; `Masked/Reading.lean` states it there for the concrete
  reading (`shvzk_masked_fitted_at`).
* `εZk_le`: `εZk t ≤ 2^-128` at `nPreZk t ≤ 2^64` under `PinnedGapSmall`; `nPreZk_le`: `nPreZk t ≤ 2^64` at
  `25 ≤ m ≤ 35` and `k_log ≤ m`.

The plan's first caveat: every hm96 leaf of the run's view is among the model's `Pre` (`LeafPos`): level 0's
codeword positions, each repetition's pads positions and `τ`'s commitment, both repetitions. The proof frames' other
leaves (levels ≥ 1) carry no hiding salt the model draws: they are the Ligerito prover `P`'s bytes, a function of the
masked values and the coins, inside `Table.View`. `card_leafPos_eq` counts `LeafPos` at `nPreZk t`; that Core's
messages carry no other hiding leaf is part of `Realizes`.
-/

set_option autoImplicit false

namespace FlockArgument.Masked

open Verity Verity.Flock Verity.Flock.Argument FlockArgument FlockDeploy
open FlockSoundness FlockSoundness.Discharge FlockSoundness.Discharge.Composed FlockSoundness.Discharge.ZkEveryCoin
open FlockSoundness.Refine FlockSoundness.Model FlockSoundness.Discharge.ZkSession
open Rounds (Message History)
open scoped ENNReal

local notation "𝔽" => FlockLevel3.GF128

set_option synthInstance.maxSize 100000
set_option synthInstance.maxHeartbeats 1000000 -- instance search over the view's and the randomness's product types

/-! ## The plan's second caveat: level 0's length is the executable's `d` -/

/-- Level 0 of `Zk.schedule`'s schedule has `d = cols + rate`, and two levels or more. -/
def level0Seam (wide : Bool) (m : ℕ) : Bool :=
  match _root_.Flock.Zk.schedule wide m with
  | .ok (sch, _) => (sch.levels.getD 0 default).d == (sch.levels.getD 0 default).cols + (sch.levels.getD 0 default).rate
      && decide (2 ≤ sch.levels.size)
  | .error _ => true

/-- **Every `m` `Zk.schedule` accepts meets `level0Seam`**, by the kernel's evaluation. -/
theorem level0Seam_all (wide : Bool) : ∀ m, 25 ≤ m → m ≤ 35 → level0Seam wide m = true := by
  intro m h1 h2; cases wide <;> interval_cases m <;> decide +kernel

/-- **The plan's second caveat**: the model's level-0 codeword length (`(schedOf sch).level₀.logLen`) is the
executable's level-0 `d`, at every schedule `Zk.schedule` returns. -/
theorem logLen_eq_d {wide : Bool} {m : ℕ} {sch : _root_.Flock.Schedule} {tPad : ℕ}
    (h : _root_.Flock.Zk.schedule wide m = .ok (sch, tPad)) :
    (schedOf sch).level₀.logLen = (sch.levels.getD 0 default).d := by
  obtain ⟨h1, h2, -⟩ := ZkLink.schedule_spec h
  have hs := level0Seam_all wide m h1 h2
  unfold level0Seam at hs
  rw [h] at hs
  simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hs
  obtain ⟨hd, hsz⟩ := hs
  have hne : sch.levels.toList ≠ [] := List.ne_nil_of_length_pos (by rw [Array.length_toList]; omega)
  obtain ⟨l, ls, hl⟩ := List.exists_cons_of_ne_nil hne
  have h0 : sch.levels.getD 0 default = l := by
    rw [Array.getD_eq_getD_getElem?, ← Array.getElem?_toList, hl]; rfl
  simp only [Accounting.Schedule.level₀, schedOf, hl, List.map_cons, List.headD_cons, Accounting.Level.logLen, levelOf]
  rw [h0] at hd ⊢
  omega

/-! ## The tape window -/

/-- **The honest prover's finite tape**: a finite type `Tp` read as a masked tape, whose uniform law is the honest
prover's randomness. -/
structure TapeWindow where
  Tp : Type
  [fin : Fintype Tp]
  [ne : Nonempty Tp]
  tape : Tp → ByteArray × FlockComplete.TapeZk

attribute [instance] TapeWindow.fin TapeWindow.ne

/-- The masked tape of one executable cell: `exeTape` at the cell (every table reads it; the run has one), its mask words
table `0`'s slot bits (`TapeZk.mask`, `wordOfBits`). -/
noncomputable def maskTape (cell : Claims.ZKMal.Masked.ExeCell) : FlockComplete.TapeZk :=
  { Claims.ZKMal.Masked.exeTape (fun _ => cell) with
    mask := fun c k => if c = 0 then
      (if hk : k < 2 ^ 35 then Claims.ZKMal.Masked.wordOfBits (cell.1.1 ⟨k, hk⟩) else 0) else 0 }

/-- **The window**: the nonce's 32 bytes and one executable cell, each field of the masked tape at its executable
index. -/
noncomputable def windowZk : TapeWindow where
  Tp := (Fin 32 → UInt8) × Claims.ZKMal.Masked.ExeCell
  fin := @instFintypeProd _ _ inferInstance Claims.ZKMal.Masked.ExeCell.fintype
  ne := ⟨(fun _ => 0, Classical.arbitrary _)⟩
  tape x := (⟨Array.ofFn x.1⟩, maskTape x.2)

/-! ## The view and the simulator -/

/-- **What the verifier observes of one run**: the history Core's run of `Masked.protocol s` leaves, every position's
message, or the run's error. Its verdict round reads every earlier position, so this is its whole view. -/
def viewZk (s : Setting) (prover : Rounds.Reply Ask) (first : Message) (ω : Live s) : Except String History :=
  runAtWith Verity.Flock.Masked.ops s first prover ω

/-- The reply function that sends `msgs p` at each position. -/
def replyOf (msgs : ℕ → Option Message) : Rounds.Reply Ask := fun p _ _ => .ok (msgs p)

/-- **The prover's nonce**: the 32 bytes Core's position `0` carries in the clear (`honestReplyWith`). It reads no witness,
and the table model draws none, so a reading takes it beside the model's output. -/
abbrev Nonce : Type := Fin 32 → UInt8

/-- **The reading of a table model at Core's coins**: the table's coin vector at Core's coins (`cz`), and each position's
message as a function of the prover's nonce and the table's output there (`msgs`). It reads no witness. -/
structure CoreReading (C : CoinedSetup) (s : Setting) where
  cz : Message × Live s → CoinsZK C.Rest
  msgs : ∀ c : Message × Live s, Nonce → (C.T (cz c)).tab.View ⊕ (C.T (cz c)).tab.Cut → ℕ → Option Message

variable {C : CoinedSetup} {s : Setting}

/-- **The simulator** at Core's coins `c`: a uniform nonce and the table simulator's output at `R.cz c` on the dummy
witness `w0` (`simAll`), over uniform simulator randomness and salts, read as Core's messages, and Core's run of
`Masked.protocol s` at `c` against them. -/
noncomputable def simZk (R : CoreReading C s) (w0 : Witness C.S.m) (u : Unit × (Message × Live s)) :
    PMF (Except String History) :=
  (PMF.uniformOfFintype (Nonce × ((C.T (R.cz u.2)).tab.SimRand × ((C.T (R.cz u.2)).tab.Hid → ZkView.Salt)))).map
    fun p => viewZk s (replyOf (R.msgs u.2 p.1 (simAll C (R.cz u.2) w0 p.2.1 p.2.2))) u.2.1 u.2.2

/-- **The refinement, open**: on a witness `w` satisfying `t`, the model's witness `wit w` is valid, and at every Core coin
vector `c` the run of the honest prover `hon` has, over the window `W`, the law of Core's run against a uniform nonce and the honest table output
(`outExe`) at `R.cz c`, read by `R.msgs`. The honest masked session's messages are a function of its nonce and the
table's view at the coins it reads: its rows' leaves, its round bodies, its proof files. -/
structure Realizes (R : CoreReading C s) (t : _root_.Flock.Stmt) (W : TapeWindow)
    (hon : Claims.Flock.Wit → ByteArray × FlockComplete.TapeZk → Rounds.Reply Ask)
    (wit : Claims.Flock.Wit → Witness C.S.m) : Prop where
  valid : ∀ w, Traced t w → C.Valid (wit w)
  law : ∀ w, Traced t w → ∀ c : Message × Live s,
    (PMF.uniformOfFintype W.Tp).map (fun x => viewZk s (hon w (W.tape x)) c.1 c.2) =
      (PMF.uniformOfFintype (Nonce × ((C.T (R.cz c)).tab.Rand × ((C.T (R.cz c)).tab.Hid → ZkView.Salt)))).map fun p =>
        viewZk s (replyOf (R.msgs c p.1 (outExe C (R.cz c) (wit w) p.2.1 p.2.2))) c.1 c.2

/-- The hm96 leaf's hiding gap at the pinned key, at which `Claims.Hm96Hiding` holds with no hypothesis
(`hm96Hiding_gap`). -/
noncomputable def δ₁ : ℝ≥0∞ :=
  ENNReal.ofReal (FlockSoundness.CROnly.hidingGap ZkView.My ZkView.saltHash)

/-- **The model at one coin vector `c0`**, for an event of the output there alone: `coin_close_le` at `c0`. -/
theorem coin_close_at (hC : CoinedOK execArith (fOf _root_.Flock.Zk.PAD_C) C) {δ : ℝ≥0∞}
    (hT1 : Claims.Hm96Hiding ZkView.My ZkView.saltHash δ) (w w0 : Witness C.S.m) (hv : C.Valid w)
    (hreg : ∀ c, (C.T c).tab.sReg w = (C.T c).tab.pubReg) (c0 : CoinsZK C.Rest)
    (F : (C.T c0).tab.View ⊕ (C.T c0).tab.Cut → Prop) :
    Verity.Game.prCoin (fun p : (C.T c0).tab.Rand × ((C.T c0).tab.Hid → ZkView.Salt) => F (outExe C c0 w p.1 p.2))
        ≤ Verity.Game.prCoin (fun p : (C.T c0).tab.SimRand × ((C.T c0).tab.Hid → ZkView.Salt) => F (simAll C c0 w0 p.1 p.2))
          + 2 * Fintype.card (ZkView.LeafPos C.z) * δ
      ∧ Verity.Game.prCoin (fun p : (C.T c0).tab.SimRand × ((C.T c0).tab.Hid → ZkView.Salt) => F (simAll C c0 w0 p.1 p.2))
        ≤ Verity.Game.prCoin (fun p : (C.T c0).tab.Rand × ((C.T c0).tab.Hid → ZkView.Salt) => F (outExe C c0 w p.1 p.2))
          + 2 * Fintype.card (ZkView.LeafPos C.z) * δ := by
  have h := coin_close_le C hC hT1 w w0 hv hreg
    (fun c' v => ∀ e : c' = c0, F (cast (congrArg (fun c => (C.T c).tab.View ⊕ (C.T c).tab.Cut) e) v)) c0
  simpa using h

/-- **SHVZK at Core's run from a reading of the table model**, for the named simulator `simZk R w0`: under the model's
facts (`CoinedOK`), with every valid model witness's region values the public ones at every coin vector, and the
refinement `Realizes`, Core's run of `Masked.protocol s` against the honest prover `hon` on the window `W` is
`Verity.Security.SHVZK` within `2·|LeafPos|·δ₁` in total variation. -/
theorem shvzk_of_reading_at (hC : CoinedOK execArith (fOf _root_.Flock.Zk.PAD_C) C) (R : CoreReading C s)
    (t : _root_.Flock.Stmt) (W : TapeWindow)
    (hon : Claims.Flock.Wit → ByteArray × FlockComplete.TapeZk → Rounds.Reply Ask) (wit : Claims.Flock.Wit → Witness C.S.m)
    (hR : Realizes R t W hon wit)
    (hreg : ∀ c w, C.Valid w → (C.T c).tab.sReg w = (C.T c).tab.pubReg) {δ : ℝ≥0∞}
    (hT1 : Claims.Hm96Hiding ZkView.My ZkView.saltHash δ) (w0 : Witness C.S.m) :
    Security.SHVZK (Dist := PMF) (fun (_ : Unit) w => Traced t w)
      (fun _ w x => hon w (W.tape x)) (fun c : Message × Live s => c)
      (fun prover c _ => viewZk s prover c.1 c.2) (PMF.uniformOfFintype W.Tp)
      (· = simZk R w0) (StatClose (2 * Fintype.card (ZkView.LeafPos C.z) * δ)) := by
  intro _
  refine ⟨_, rfl, fun u w hw => ?_⟩
  obtain ⟨_, c⟩ := u
  show StatClose _ ((PMF.uniformOfFintype W.Tp).map fun x => viewZk s (hon w (W.tape x)) c.1 c.2)
    (simZk R w0 ((), c))
  rw [hR.law w hw c]
  refine StatClose.of_prCoin fun E => ?_
  have h := fun n : Nonce => coin_close_at hC hT1
    (wit w) w0 (hR.valid w hw) (fun c' => hreg c' (wit w) (hR.valid w hw)) (R.cz c)
    fun v => E (viewZk s (replyOf (R.msgs c n v)) c.1 c.2)
  rw [FlockSoundness.ZK.prCoin_prod_split (fun (n : Nonce) (p : (C.T (R.cz c)).tab.Rand × _) =>
      E (viewZk s (replyOf (R.msgs c n (outExe C (R.cz c) (wit w) p.1 p.2))) c.1 c.2)),
    FlockSoundness.ZK.prCoin_prod_split (fun (n : Nonce) (p : (C.T (R.cz c)).tab.SimRand × _) =>
      E (viewZk s (replyOf (R.msgs c n (simAll C (R.cz c) w0 p.1 p.2))) c.1 c.2))]
  constructor
  · calc _ ≤ Verity.Game.avg (fun n : Nonce => _ + 2 * Fintype.card (ZkView.LeafPos C.z) * δ) :=
          Verity.Game.avg_mono fun n => (h n).1
      _ = _ := by rw [Verity.Game.avg_add, Verity.Game.avg_const]
  · calc _ ≤ Verity.Game.avg (fun n : Nonce => _ + 2 * Fintype.card (ZkView.LeafPos C.z) * δ) :=
          Verity.Game.avg_mono fun n => (h n).2
      _ = _ := by rw [Verity.Game.avg_add, Verity.Game.avg_const]

/-- `shvzk_of_reading_at` at the pinned key's gap `δ₁`, at which hm96 hides with no hypothesis (`hm96Hiding_gap`). -/
theorem shvzk_of_reading (hC : CoinedOK execArith (fOf _root_.Flock.Zk.PAD_C) C) (R : CoreReading C s)
    (t : _root_.Flock.Stmt) (W : TapeWindow)
    (hon : Claims.Flock.Wit → ByteArray × FlockComplete.TapeZk → Rounds.Reply Ask) (wit : Claims.Flock.Wit → Witness C.S.m)
    (hR : Realizes R t W hon wit)
    (hreg : ∀ c w, C.Valid w → (C.T c).tab.sReg w = (C.T c).tab.pubReg) (w0 : Witness C.S.m) :
    Security.SHVZK (Dist := PMF) (fun (_ : Unit) w => Traced t w)
      (fun _ w x => hon w (W.tape x)) (fun c : Message × Live s => c)
      (fun prover c _ => viewZk s prover c.1 c.2) (PMF.uniformOfFintype W.Tp)
      (· = simZk R w0) (StatClose (2 * Fintype.card (ZkView.LeafPos C.z) * δ₁)) :=
  shvzk_of_reading_at hC R t W hon wit hR hreg (FlockSoundness.CROnly.hm96Hiding_gap ZkView.My ZkView.saltHash) w0

/-! ## At a fitted masked session -/

/-- The pre-final hm96 leaves of the masked table at `t`: level 0's `2^d` codeword positions, each repetition's `padN`
pads positions and its commitment to `τ`, with `d` the executable's level-0 length and `padN` the pads code's length
`(len + K_PAD).nextPowerOfTwo · 2^INNER_LOG_INV_RATE`. -/
def nPreZk (t : _root_.Flock.Stmt) : ℕ :=
  match _root_.Flock.Zk.schedule t.wideLeaf t.m with
  | .ok (sch, _) =>
    2 ^ (sch.levels.getD 0 default).d +
      2 * (((_root_.Flock.Zk.PadLayout.new t.m t.c.kLog sch.k0).len + _root_.Flock.Zk.K_PAD).nextPowerOfTwo *
        2 ^ _root_.Flock.Zk.INNER_LOG_INV_RATE) + 2
  | .error _ => 0

/-- Level 0 of `Zk.schedule`'s schedule has `d ≤ 62`, and `k₀ ≤ 64`. -/
def nPreSeam (wide : Bool) (m : ℕ) : Bool :=
  match _root_.Flock.Zk.schedule wide m with
  | .ok (sch, _) => decide ((sch.levels.getD 0 default).d ≤ 62 ∧ sch.k0 ≤ 64)
  | .error _ => true

/-- **Every `m` the masked setup takes meets `nPreSeam`**, by the kernel's evaluation. -/
theorem nPreSeam_all (wide : Bool) : ∀ m, 25 ≤ m → m ≤ 35 → nPreSeam wide m = true := by
  intro m h1 h2; cases wide <;> interval_cases m <;> decide +kernel

/-- **The table has at most `2^64` pre-final leaves** at `25 ≤ m ≤ 35` and `k_log ≤ m`: level 0's `2^d ≤ 2^62`
(`nPreSeam_all`) and each pads code at most `2^20·2^3` (`Nat.nextPowerOfTwo_le`, the pads layout's length below
`2^20 − K_PAD`). -/
theorem nPreZk_le {t : _root_.Flock.Stmt} (h1 : 25 ≤ t.m) (h2 : t.m ≤ 35) (hk : t.c.kLog ≤ t.m) :
    nPreZk t ≤ 2 ^ 64 := by
  have hs := nPreSeam_all t.wideLeaf t.m h1 h2
  unfold nPreSeam at hs
  unfold nPreZk
  split
  · next sch tp hz =>
    rw [hz] at hs
    simp only [decide_eq_true_eq] at hs
    obtain ⟨hd, hk0⟩ := hs
    have hlen : (_root_.Flock.Zk.PadLayout.new t.m t.c.kLog sch.k0).len + _root_.Flock.Zk.K_PAD ≤ 2 ^ 20 := by
      simp only [_root_.Flock.Zk.PadLayout.new, _root_.Flock.Zk.PadLayout.len, _root_.Flock.Zk.PadLayout.tw,
        _root_.Flock.Zk.PadLayout.hab, _root_.Flock.Zk.PadLayout.zp, _root_.Flock.Zk.PadLayout.lc,
        _root_.Flock.Zk.PadLayout.fc, _root_.Flock.Zk.PadLayout.fa, _root_.Flock.Zk.K_PAD]
      omega
    have hN := Nat.nextPowerOfTwo_le hlen ⟨20, rfl⟩
    have hd' : 2 ^ (sch.levels.getD 0 default).d ≤ 2 ^ 62 := Nat.pow_le_pow_right (by norm_num) hd
    simp only [_root_.Flock.Zk.INNER_LOG_INV_RATE]
    have : 2 * (((_root_.Flock.Zk.PadLayout.new t.m t.c.kLog sch.k0).len + _root_.Flock.Zk.K_PAD).nextPowerOfTwo * 2 ^ 3)
        ≤ 2 * (2 ^ 20 * 2 ^ 3) := by gcongr
    have e : (2 : ℕ) ^ 64 = 2 ^ 62 + 3 * 2 ^ 62 := by norm_num
    have e2 : (2 : ℕ) * (2 ^ 20 * 2 ^ 3) + 2 ≤ 3 * 2 ^ 62 := by norm_num
    omega
  · exact Nat.zero_le _

/-- **The SHVZK distance at the run**: `2·nPre·δ₁`, both repetitions' leaves counted in `nPreZk`. -/
noncomputable def εZk (t : _root_.Flock.Stmt) : ℝ≥0∞ := 2 * (nPreZk t : ℝ≥0∞) * δ₁

/-- **The model's leaves are the run's `nPreZk t`**: at a masked table whose schedule and `t_pad` are `Zk.schedule`'s at
`t`, `LeafPos` has `2^d + 2·padN + 2` positions (`coined_card_pre`, `card_pre`, with `d` level 0's length by
`logLen_eq_d`). -/
theorem card_leafPos_eq (P : LigProver) {mPts : ℕ} (Tz : TabZK 𝔽 mPts) (t : _root_.Flock.Stmt)
    {sch : _root_.Flock.Schedule} {tPad : ℕ} (hz : _root_.Flock.Zk.schedule t.wideLeaf t.m = .ok (sch, tPad))
    (hsch : Tz.sch = schedOf sch) (c : CoinsZK (coinedOf P Tz t).Rest) :
    Fintype.card (ZkView.LeafPos (coinedOf P Tz t).z) = nPreZk t := by
  have ht : Tz.t ≤ 2 ^ Tz.sch.level₀.logLen := le_trans (Nat.le_add_left _ _) Tz.hpad.hk
  have hN : _root_.Flock.Zk.Q ≤ padNOf Tz t := by
    unfold padNOf
    have h1 := Nat.le_nextPowerOfTwo (padLenOf Tz t + _root_.Flock.Zk.K_PAD)
    have h2 : 1 ≤ 2 ^ _root_.Flock.Zk.INNER_LOG_INV_RATE := Nat.one_le_two_pow
    have h3 : _root_.Flock.Zk.Q ≤ _root_.Flock.Zk.K_PAD := by decide
    calc _root_.Flock.Zk.Q ≤ padLenOf Tz t + _root_.Flock.Zk.K_PAD := le_trans h3 (Nat.le_add_left _ _)
      _ ≤ _ := h1
      _ ≤ _ := Nat.le_mul_of_pos_right _ h2
  rw [← card_pre (coinedOf P Tz t) c, coined_card_pre P Tz t c ht hN]
  unfold nPreZk padNOf padLenOf
  rw [hz]
  dsimp only
  rw [hsch, logLen_eq_d hz]
  rfl

/-- **The pinned key's hiding gap is below `2^-193`.** Not a random-oracle idealisation and no assumption on SHA-512:
hm96 hiding at the gap is proved (`hm96Hiding_gap`), and the leftover hash lemma bounds the gap on average over the keys
of the universal family (`sum_hidingGap_le`), with Markov bounding the share of bad keys (`card_hidingGap_gt`). That the
one pinned key `κ₀` is a good key is a statement about one fixed number, open: it is a statement about one pinned key of
a universal family, proved only on average over the family. It is the deployed premise `hash-derived-key`
(`Assumptions.Zk.HashDerivedKeyHm96`: hm96 hiding at `2^-193` at the pinned key) read through the gap;
`shvzk_of_masked_fitted_key` (`Masked/Shvzk.lean`) takes that premise itself. It is read only for the numbers
(`εZk_le`). -/
def PinnedGapSmall : Prop := δ₁ ≤ (2 : ℝ≥0∞) ^ (-193 : ℤ)

/-- **The SHVZK distance in numbers**: at most `2^-128` where the table has at most `2^64` pre-final leaves, under
`PinnedGapSmall`. -/
theorem εZk_le (hgap : PinnedGapSmall) {t : _root_.Flock.Stmt} (hn : nPreZk t ≤ 2 ^ 64) :
    εZk t ≤ (2 : ℝ≥0∞) ^ (-128 : ℤ) := by
  unfold εZk
  have hn' : (nPreZk t : ℝ≥0∞) ≤ (2 : ℝ≥0∞) ^ (64 : ℕ) := by exact_mod_cast hn
  calc 2 * (nPreZk t : ℝ≥0∞) * δ₁ ≤ 2 * (2 : ℝ≥0∞) ^ (64 : ℕ) * (2 : ℝ≥0∞) ^ (-193 : ℤ) := by
        gcongr
        exact hgap
    _ = (2 : ℝ≥0∞) ^ ((65 : ℕ) : ℤ) * (2 : ℝ≥0∞) ^ (-193 : ℤ) := by rw [zpow_natCast]; ring
    _ = (2 : ℝ≥0∞) ^ (-128 : ℤ) := by
        rw [← ENNReal.zpow_add (by norm_num) (by norm_num)]
        norm_num

end FlockArgument.Masked
