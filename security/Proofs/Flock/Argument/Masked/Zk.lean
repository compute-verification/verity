import Proofs.Flock.Argument.Masked.Complete
import Proofs.Flock.Argument.Masked.Setup
import Proofs.Flock.Soundness.Discharge.ZkEveryCoin.Headline
import Proofs.Flock.Soundness.Discharge.Composed.Setup
import Proofs.Flock.Soundness.CROnly.Hiding
import Proofs.Flock.Claims.ZK.ExeLayout
import Proofs.Flock.Claims.ZK.MaskTape
import Proofs.Flock.Veil

/-!
# Special honest-verifier zero knowledge of a masked run, from a reading of the table model

`shvzk_of_reading_at`: if the honest prover's run has the distribution of a reading of the table model's output
(`Realizes`), the simulator `simZk`, which reads no witness, is within `2·|LeafPos|·δ` of it at every coin vector, where
hm96 hides at `δ`. `εZk_le` and `nPreZk_le` give the numbers.
-/

namespace FlockArgument.Masked

open Verity Verity.Flock Verity.Flock.Argument FlockArgument FlockDeploy
open FlockSoundness FlockSoundness.Discharge FlockSoundness.Discharge.Composed FlockSoundness.Discharge.ZkEveryCoin
open FlockSoundness.Refine FlockSoundness.Model FlockSoundness.Discharge.ZkSession
open Rounds (Message History)
open scoped ENNReal

local notation "𝔽" => FlockLevel3.GF128

set_option synthInstance.maxSize 100000
set_option synthInstance.maxHeartbeats 1000000 -- instance search over the view's and the randomness's product types

/-- Level 0 of `Zk.schedule`'s schedule has `d = cols + rate` and `d ≤ 62`, there are two levels or more,
`k₀ ≤ 64`, and its Ligerito coins are the deployed verifier's `k₀ + 7 + 11R` rounds. -/
def level0Seam (wide : Bool) (m : ℕ) : Bool :=
  match _root_.Flock.Zk.schedule wide m with
  | .ok (sch, _) =>
    let l := sch.levels.getD 0 default
    decide (l.d = l.cols + l.rate ∧ 2 ≤ sch.levels.size ∧ l.d ≤ 62 ∧ sch.k0 ≤ 64 ∧
      (_root_.Flock.ZkServer.Session.ligeritoCoins sch).size = sch.k0 + 7 + 11 * (sch.levels.size - 1))
  | .error _ => true

/-- Every `m` `Zk.schedule` accepts meets `level0Seam`. -/
theorem level0Seam_all (wide : Bool) : ∀ m, 25 ≤ m → m ≤ 35 → level0Seam wide m = true := by
  intro m h1 h2; cases wide <;> interval_cases m <;> decide +kernel

/-- `level0Seam`'s facts, at every schedule `Zk.schedule` returns. -/
theorem level0_of_schedule {wide : Bool} {m : ℕ} {sch : _root_.Flock.Schedule} {tPad : ℕ}
    (h : _root_.Flock.Zk.schedule wide m = .ok (sch, tPad)) :
    (sch.levels.getD 0 default).d = (sch.levels.getD 0 default).cols + (sch.levels.getD 0 default).rate ∧
      2 ≤ sch.levels.size ∧ (sch.levels.getD 0 default).d ≤ 62 ∧ sch.k0 ≤ 64 ∧
        (_root_.Flock.ZkServer.Session.ligeritoCoins sch).size = sch.k0 + 7 + 11 * (sch.levels.size - 1) := by
  obtain ⟨h1, h2, -⟩ := ZkLink.schedule_spec h
  have hs := level0Seam_all wide m h1 h2
  unfold level0Seam at hs
  rw [h] at hs
  exact of_decide_eq_true hs

/-- The model's level-0 codeword length is the executable's level-0 `d`, at every schedule `Zk.schedule` returns. -/
theorem logLen_eq_d {wide : Bool} {m : ℕ} {sch : _root_.Flock.Schedule} {tPad : ℕ}
    (h : _root_.Flock.Zk.schedule wide m = .ok (sch, tPad)) :
    (schedOf sch).level₀.logLen = (sch.levels.getD 0 default).d := by
  obtain ⟨hd, hsz, -⟩ := level0_of_schedule h
  have hne : sch.levels.toList ≠ [] := List.ne_nil_of_length_pos (by rw [Array.length_toList]; omega)
  obtain ⟨l, ls, hl⟩ := List.exists_cons_of_ne_nil hne
  have h0 : sch.levels.getD 0 default = l := by
    rw [Array.getD_eq_getD_getElem?, ← Array.getElem?_toList, hl]; rfl
  simp only [Accounting.Schedule.level₀, schedOf, hl, List.map_cons, List.headD_cons, Accounting.Level.logLen, levelOf]
  rw [h0] at hd ⊢
  omega

/-- The honest prover's finite tape: a finite type read as a masked tape, whose uniform distribution is the honest
prover's randomness. -/
structure TapeWindow where
  Tp : Type
  [fin : Fintype Tp]
  [ne : Nonempty Tp]
  tape : Tp → ByteArray × FlockComplete.TapeZk

attribute [instance] TapeWindow.fin TapeWindow.ne

/-- The masked tape of one executable cell. -/
noncomputable def maskTape (cell : Claims.ZKMal.Masked.ExeCell) : FlockComplete.TapeZk :=
  { Claims.ZKMal.Masked.exeTape (fun _ => cell) with
    mask := fun c k => if c = 0 then
      (if hk : k < 2 ^ 35 then Claims.ZKMal.Masked.wordOfBits (cell.1.1 ⟨k, hk⟩) else 0) else 0 }

/-- The window: the nonce's 32 bytes and one executable cell, each field of the masked tape at its executable index. -/
noncomputable def windowZk : TapeWindow where
  Tp := (Fin 32 → UInt8) × Claims.ZKMal.Masked.ExeCell
  fin := @instFintypeProd _ _ inferInstance Claims.ZKMal.Masked.ExeCell.fintype
  ne := ⟨(fun _ => 0, Classical.arbitrary _)⟩
  tape x := (⟨Array.ofFn x.1⟩, maskTape x.2)

/-- What the verifier observes of one run: every position's message, or the run's error. -/
def viewZk (s : Setting) (prover : Rounds.Reply Ask) (first : Message) (ω : Live s) : Except String History :=
  runAtWith Verity.Flock.Masked.ops s first prover ω

/-- Special honest-verifier zero knowledge at the statement `t`, within `ε`. The view simulated is an honest verifier's:
`view σ first ω` of one run against `σ = honest w ρ`. The one simulator `sim` is given the verifier's first message and
live coins in advance and no witness. For every witness satisfying `t` and each such pair, the view's distribution over
the honest prover's uniform tape `ρ` alone is within statistical distance `ε` of the simulator's. -/
def ShvzkWithin {s : Setting} (t : _root_.Flock.Stmt) (W : TapeWindow) {P : Type*} {V : Type}
    (honest : Claims.Flock.Wit → ByteArray × FlockComplete.TapeZk → P) (view : P → Message → Live s → V)
    (sim : Unit × (Message × Live s) → PMF V) (ε : ℝ≥0∞) : Prop :=
  Security.SHVZK (Dist := PMF) (fun (_ : Unit) w => Traced t w) (fun _ w x => honest w (W.tape x))
    (fun c : Message × Live s => c) (fun σ c _ => view σ c.1 c.2) (PMF.uniformOfFintype W.Tp) (· = sim) (StatClose ε)

/-- A larger distance holds where a smaller one does. -/
theorem ShvzkWithin.mono {s : Setting} {t : _root_.Flock.Stmt} {W : TapeWindow} {P : Type*} {V : Type}
    {honest : Claims.Flock.Wit → ByteArray × FlockComplete.TapeZk → P} {view : P → Message → Live s → V}
    {sim : Unit × (Message × Live s) → PMF V} {ε ε' : ℝ≥0∞} (h : ShvzkWithin t W honest view sim ε) (hε : ε ≤ ε') :
    ShvzkWithin t W honest view sim ε' := fun u =>
  let ⟨S, hS, hcl⟩ := h u
  ⟨S, hS, fun c w hw => (hcl c w hw).mono hε⟩

/-- The reply function that sends `msgs p` at each position. -/
def replyOf (msgs : ℕ → Option Message) : Rounds.Reply Ask := fun p _ _ => .ok (msgs p)

/-- The prover's nonce, sent in the clear at position `0`; it reads no witness. -/
abbrev Nonce : Type := Fin 32 → UInt8

/-- The table's coin vector at Core's coins, and each position's message as a function of the prover's nonce and the
table's output there. It reads no witness. -/
structure CoreReading (C : CoinedSetup) (s : Setting) where
  cz : Message × Live s → CoinsZK C.Rest
  msgs : ∀ c : Message × Live s, Nonce → (C.T (cz c)).tab.View ⊕ (C.T (cz c)).tab.Cut → ℕ → Option Message

variable {C : CoinedSetup} {s : Setting}

/-- The simulator at Core's coins `c`: Core's run at `c` against the messages read from a uniform nonce and the table
simulator's output on the dummy witness `w0`. -/
noncomputable def simZk (R : CoreReading C s) (w0 : Witness C.S.m) (u : Unit × (Message × Live s)) :
    PMF (Except String History) :=
  (PMF.uniformOfFintype (Nonce × ((C.T (R.cz u.2)).tab.SimRand × ((C.T (R.cz u.2)).tab.Hid → ZkView.Salt)))).map
    fun p => viewZk s (replyOf (R.msgs u.2 p.1 (simAll C (R.cz u.2) w0 p.2.1 p.2.2))) u.2.1 u.2.2

/-- On every witness satisfying `t` and at every coin vector, the honest prover's run, over the window, has the
distribution of Core's run against a uniform nonce and the honest table output, read by `R`. -/
structure Realizes (R : CoreReading C s) (t : _root_.Flock.Stmt) (W : TapeWindow)
    (hon : Claims.Flock.Wit → ByteArray × FlockComplete.TapeZk → Rounds.Reply Ask)
    (wit : Claims.Flock.Wit → Witness C.S.m) : Prop where
  valid : ∀ w, Traced t w → C.Valid (wit w)
  law : ∀ w, Traced t w → ∀ c : Message × Live s,
    (PMF.uniformOfFintype W.Tp).map (fun x => viewZk s (hon w (W.tape x)) c.1 c.2) =
      (PMF.uniformOfFintype (Nonce × ((C.T (R.cz c)).tab.Rand × ((C.T (R.cz c)).tab.Hid → ZkView.Salt)))).map fun p =>
        viewZk s (replyOf (R.msgs c p.1 (outExe C (R.cz c) (wit w) p.2.1 p.2.2))) c.1 c.2

/-- The hm96 leaf's hiding gap at the pinned key, at which hm96 hides with no hypothesis. -/
noncomputable def δ₁ : ℝ≥0∞ :=
  ENNReal.ofReal (FlockSoundness.CROnly.hidingGap ZkView.My ZkView.saltHash)

/-- At one coin vector `c0`, the model's honest and simulated outputs give any event probabilities within
`2·|LeafPos|·δ`. -/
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

/-- Special honest-verifier zero knowledge at Core's run from a reading of the table model, within `2·|LeafPos|·δ` where
hm96 hides at `δ`. -/
theorem shvzk_of_reading_at (hC : CoinedOK execArith (fOf _root_.Flock.Zk.PAD_C) C) (R : CoreReading C s)
    (t : _root_.Flock.Stmt) (W : TapeWindow)
    (hon : Claims.Flock.Wit → ByteArray × FlockComplete.TapeZk → Rounds.Reply Ask) (wit : Claims.Flock.Wit → Witness C.S.m)
    (hR : Realizes R t W hon wit)
    (hreg : ∀ c w, C.Valid w → (C.T c).tab.sReg w = (C.T c).tab.pubReg) {δ : ℝ≥0∞}
    (hT1 : Claims.Hm96Hiding ZkView.My ZkView.saltHash δ) (w0 : Witness C.S.m) :
    ShvzkWithin t W hon (viewZk s) (simZk R w0) (2 * Fintype.card (ZkView.LeafPos C.z) * δ) := by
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

/-- `shvzk_of_reading_at` at the pinned key's gap `δ₁`. -/
theorem shvzk_of_reading (hC : CoinedOK execArith (fOf _root_.Flock.Zk.PAD_C) C) (R : CoreReading C s)
    (t : _root_.Flock.Stmt) (W : TapeWindow)
    (hon : Claims.Flock.Wit → ByteArray × FlockComplete.TapeZk → Rounds.Reply Ask) (wit : Claims.Flock.Wit → Witness C.S.m)
    (hR : Realizes R t W hon wit)
    (hreg : ∀ c w, C.Valid w → (C.T c).tab.sReg w = (C.T c).tab.pubReg) (w0 : Witness C.S.m) :
    ShvzkWithin t W hon (viewZk s) (simZk R w0) (2 * Fintype.card (ZkView.LeafPos C.z) * δ₁) :=
  shvzk_of_reading_at hC R t W hon wit hR hreg (FlockSoundness.CROnly.hm96Hiding_gap ZkView.My ZkView.saltHash) w0

/-- The pre-final hm96 leaves of the masked table at `t`: level 0's `2^d` codeword positions, and each repetition's pads
positions and commitment to `τ`. -/
def nPreZk (t : _root_.Flock.Stmt) : ℕ :=
  match _root_.Flock.Zk.schedule t.wideLeaf t.m with
  | .ok (sch, _) =>
    2 ^ (sch.levels.getD 0 default).d +
      2 * (((_root_.Flock.Zk.PadLayout.new t.m t.c.kLog sch.k0).len + _root_.Flock.Zk.K_PAD).nextPowerOfTwo *
        2 ^ _root_.Flock.Zk.INNER_LOG_INV_RATE) + 2
  | .error _ => 0

/-- The table has at most `2^64` pre-final leaves at `m ≤ 35` and `k_log ≤ m`. -/
theorem nPreZk_le {t : _root_.Flock.Stmt} (h2 : t.m ≤ 35) (hk : t.c.kLog ≤ t.m) : nPreZk t ≤ 2 ^ 64 := by
  unfold nPreZk
  split
  · next sch tp hz =>
    obtain ⟨-, -, hd, hk0, -⟩ := level0_of_schedule hz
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

/-- The zero-knowledge distance at the run: `2·nPre·δ₁`. -/
noncomputable def εZk (t : _root_.Flock.Stmt) : ℝ≥0∞ := 2 * (nPreZk t : ℝ≥0∞) * δ₁

/-- The model's leaves number `nPreZk t`, at a masked table on `Zk.schedule`'s schedule. -/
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

/-- The pinned key's hiding gap is at most `2^-193`: a statement about one fixed key of a universal family, still to be
proved. The bound is proved on average over the family; it is no assumption on SHA-512. -/
def PinnedGapSmall : Prop := δ₁ ≤ (2 : ℝ≥0∞) ^ (-193 : ℤ)

/-- `2·nPre·δ` is at most `2^-128` where `δ ≤ 2^-193` and the table has at most `2^64` pre-final leaves. -/
theorem two_nPreZk_mul_le {t : _root_.Flock.Stmt} (hn : nPreZk t ≤ 2 ^ 64) {δ : ℝ≥0∞}
    (hδ : δ ≤ (2 : ℝ≥0∞) ^ (-193 : ℤ)) :
    2 * (nPreZk t : ℝ≥0∞) * δ ≤ (2 : ℝ≥0∞) ^ (-128 : ℤ) := by
  have hn' : (nPreZk t : ℝ≥0∞) ≤ (2 : ℝ≥0∞) ^ (64 : ℕ) := by exact_mod_cast hn
  calc 2 * (nPreZk t : ℝ≥0∞) * δ ≤ 2 * (2 : ℝ≥0∞) ^ (64 : ℕ) * (2 : ℝ≥0∞) ^ (-193 : ℤ) := by gcongr
    _ = (2 : ℝ≥0∞) ^ ((65 : ℕ) : ℤ) * (2 : ℝ≥0∞) ^ (-193 : ℤ) := by rw [zpow_natCast]; ring
    _ = (2 : ℝ≥0∞) ^ (-128 : ℤ) := by
        rw [← ENNReal.zpow_add (by norm_num) (by norm_num)]
        norm_num

/-- The zero-knowledge distance is at most `2^-128` where the table has at most `2^64` pre-final leaves, under
`PinnedGapSmall`. -/
theorem εZk_le (hgap : PinnedGapSmall) {t : _root_.Flock.Stmt} (hn : nPreZk t ≤ 2 ^ 64) :
    εZk t ≤ (2 : ℝ≥0∞) ^ (-128 : ℤ) := two_nPreZk_mul_le hn hgap

end FlockArgument.Masked
