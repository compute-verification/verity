module

import all Init.Data.Array.Basic
import all Init.Data.Range.Basic
public import Proofs.Constructions.Flock.Complete.Conditions
public import Proofs.Flock.Claims.Complete.Zk.Sim
public import Proofs.Flock.Claims.Complete.Zk.Coins
public import Proofs.Flock.Claims.Complete.Zk.RankDeployed
public import Proofs.Flock.Claims.Complete.Zk.Layout
public import Proofs.Flock.Claims.ZK.OneTape
public import Proofs.Constructions.Flock.Masked.Setup
public import evidence.Reference.Flock.Session

/-!
# The honest masked prover, and the coins it is refused on

`honestReplyZk` is the deployed pure masked session as a reply function. `pr_refusedZk_le`: the live coins the honest
prover is refused on (`RefusedZk`) have probability at most `δZk t`.
-/

@[expose] public section

namespace FlockArgument.Masked

open Verity Verity.Flock Verity.Flock.Argument FlockArgument FlockDeploy
open Rounds (Message History)
open _root_.Flock (F128)

/-- The pure masked session's reply function, on the witness `w` with its mask slot set from the tape, the nonce `ρ.1`
and the masked tape `ρ.2`. It sends nothing after coins its rank check or inner proof refuses. -/
def honestReplyZk (H : Hash.Msg → Hash.Msg) (s : Setting) (t : _root_.Flock.Stmt) (w : Claims.Flock.Wit)
    (ρ : ByteArray × FlockComplete.TapeZk) : Rounds.Reply Ask :=
  honestReplyWith (fun A => FlockComplete.sessionSZk H A s.spec #[t]
    (FlockComplete.ZkTables.maskW #[t] w ρ.2.mask) ρ.2) s ρ.1

/-- A witness that satisfies the statement satisfies it with the mask slot set to any words. -/
theorem CtxZ.traced_maskW {s : Setting} {t : _root_.Flock.Stmt} (hc : CtxZ s t) {w : Claims.Flock.Wit} (hw : Traced t w)
    (μ : ℕ → ℕ → _root_.Flock.F128) : Traced t (FlockComplete.ZkTables.maskW #[t] w μ) := by
  obtain ⟨wf, h⟩ := hw
  obtain ⟨-, -, y, -, hM, -⟩ := maskedTable_of_setup (n := 0) hc.plain hc.one hc.setup
  refine ⟨wf, ?_⟩
  have e := FlockComplete.ZkTables.zOf_maskW #[t] w μ (c := 0) (Nat.zero_lt_one)
  change _root_.Flock.Readable.zOf 1 _ 0 t.m = _ at e
  rw [e]
  exact FlockSoundness.Discharge.Composed.satisfies_zWith t wf _ hM.1.m hM.1.mask
    (FlockSoundness.Discharge.Composed.maskIsolated_of_layout t wf
      (FlockSoundness.Discharge.Composed.maskLayout_of hM.1 hM.2)) _ h _ rfl

/-- The pure masked session is causal. -/
theorem causal_masked (H : Hash.Msg → Hash.Msg) (s : Setting) (t : _root_.Flock.Stmt) (w : Claims.Flock.Wit)
    (ω : FlockComplete.TapeZk) : Causal fun A => FlockComplete.sessionSZk H A s.spec #[t] w ω :=
  causal_of_sim (x := (FlockComplete.sessionPZk FlockComplete.asks FlockComplete.Hashes.pi s.spec (tabsOf #[t])
      (FlockComplete.MaskRank.masksOf #[t]) (FlockComplete.tracesOf #[t] w) ω).run)
    H (g := id) fun A => by
      obtain ⟨bs, h1, h2⟩ := FlockComplete.sessionPZk_sim H A s.spec (tabsOf #[t]) (FlockComplete.MaskRank.masksOf #[t])
        (FlockComplete.tracesOf #[t] w) ω #[]
      unfold FlockComplete.sessionSZk
      rw [h2]
      simpa using h1.symm

/-- What `Masked.verify` checks of a setting that `Masked.setup` does not: `ServedAt` at the masked tags, and the
files' port roots and form. -/
structure ServedZk (s : Setting) : Prop extends ServedAt (Verity.Flock.Masked.tags s.profile.files) true s where
  /-- The files' port roots are the statement's. -/
  ports : _root_.Flock.PortRoots.checkOf
    (_root_.Flock.ProvedScope.circuitOf (Verity.Flock.Masked.tags s.profile.files) s.profile.files.circuitFile
      s.profile.files.tables) (Verity.Flock.Masked.tags s.profile.files) s.profile.files.publicFile = .ok ()
  /-- The files are in the form the sampled audit covers. -/
  form : _root_.Flock.KsScope.checkOf
    (_root_.Flock.ProvedScope.circuitOf (Verity.Flock.Masked.tags s.profile.files) s.profile.files.circuitFile
      s.profile.files.tables) (Verity.Flock.Masked.tags s.profile.files) s.profile.files.publicFile
    s.profile.files.count (some (_root_.Flock.norm s.sample)) = .ok ()

instance instDecidableServedZk (s : Setting) : Decidable (ServedZk s) :=
  decidable_of_iff (_ ∧ _ ∧ _) ⟨fun ⟨a, b, c⟩ => ⟨a, b, c⟩, fun ⟨a, b, c⟩ => ⟨a, b, c⟩⟩

/-- The masked completeness error at one table of `t.m` variables: `2·(m − 13)` zerocheck outer coins equal to one, `2`
inner-proof coins `β = 0`, `4` for level 0's pair coins `ρ` and `4·m` for the mask-rank checks, over `2^128`. -/
noncomputable def δZk (t : _root_.Flock.Stmt) : ℝ :=
  ((2 * (t.m - 13) + 2 + 2 * 2 + 4 * t.m : ℕ) : ℝ) / 2 ^ 128

/-- The coin counts of Core's answers: the link points' `2·mPts` elements, then each round's. -/
def answerCounts (s : Setting) : List ℕ := 2 * s.spec.mPts :: (rounds s).map (·.2)

/-- The coins an answer draws, `0` past the last. -/
def countAt (s : Setting) (j : ℕ) : ℕ := (answerCounts s).getD j 0

/-- Element `e` of answer `j`, as the honest session reads it. -/
def liveCoin (s : Setting) (ω : Live s) (j e : ℕ) : F128 := FlockComplete.coinOf (liveAnswers s ω j) e

/-- The first `n` elements of a deployed coin, as Core's bits. -/
noncomputable def coinBits (n : ℕ) (c : Coin) : Fin (128 * n) → Bool :=
  ((recordWire 0).coins n).symm fun i => FlockLevel3.GF128.of (c.at i.val)

/-- A deployed coin vector truncated to the counts `L`: answer `j` is the first `L[j]` elements of coin `j`. -/
noncomputable def truncL : (L : List ℕ) → (Fin L.length → Coin) → CoinBits L
  | [], _ => ()
  | n :: L, r => (coinBits n (r 0), truncL L (Fin.tail r))

/-- The deployed coin vector `r` read as Core's live coins: each answer is the first elements of its coin. -/
noncomputable def toLive (s : Setting) (r : Fin (answerCounts s).length → Coin) : Live s := truncL (answerCounts s) r

theorem liveAnswers_eq (s : Setting) (ω : Live s) (j : ℕ) :
    liveAnswers s ω j = Claims.toMsg (bytesOf (CoinBits.list (answerCounts s) ω)[j]?) := by
  cases j with
  | zero => rfl
  | succ j => exact congrArg (fun m => Claims.toMsg (bytesOf m)) (RoundCoins.message_eq (rounds s) ω.2 j)

theorem coinRead_coinBits (n : ℕ) (c : Coin) {e : ℕ} (he : e < n) :
    coinRead (some (List.ofFn (coinBits n c))) e = c.at e := by
  have h := coinRead_ofFn 0 n (coinBits n c) ⟨e, he⟩
  rw [coinBits, Equiv.apply_symm_apply] at h
  exact h

theorem coinRead_truncL : ∀ (L : List ℕ) (r : Fin L.length → Coin) (j : ℕ) (hj : j < L.length) {e : ℕ},
    e < L[j] → coinRead (CoinBits.list L (truncL L r))[j]? e = (r ⟨j, hj⟩).at e
  | [], _, _, hj, _, _ => absurd hj (Nat.not_lt_zero _)
  | n :: _, r, 0, _, _, he => coinRead_coinBits n (r 0) he
  | _ :: L, r, j + 1, hj, _, he => coinRead_truncL L (Fin.tail r) j (by simpa using hj) he

/-- Element `e` of answer `j` of `toLive s r` is element `e` of coin `j`. -/
theorem liveCoin_toLive (s : Setting) (r : Fin (answerCounts s).length → Coin) {j e : ℕ}
    (hj : j < (answerCounts s).length) (he : e < countAt s j) :
    liveCoin s (toLive s r) j e = (Claims.coinSeq r j).at e := by
  have he' : e < (answerCounts s)[j] := by
    simpa [countAt, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hj] using he
  unfold liveCoin
  rw [liveAnswers_eq]
  refine (coinRead_truncL (answerCounts s) r j hj he').trans ?_
  simp [Claims.coinSeq, hj]

/-- Every answer of Core draws at most a deployed coin's `65536` elements. -/
def CountsFit (s : Setting) : Prop := ∀ c ∈ answerCounts s, c ≤ 65536

/-- A uniform coin's first `n ≤ 65536` elements are uniform. -/
theorem fibersEq_coinBits {n : ℕ} (hn : n ≤ 65536) : Claims.ZKMal.FibersEq (coinBits n) := by
  have h : Claims.ZKMal.FibersEq fun (c : Coin) (i : Fin n) => FlockLevel3.GF128.of (c.at i.val) := by
    rw [show (fun (c : Coin) (i : Fin n) => FlockLevel3.GF128.of (c.at i.val)) =
      fun c i => FlockLevel3.GF128.of (c (Fin.castLE hn i)) from
        funext₂ fun c i => congrArg FlockLevel3.GF128.of (dite_eq_left (i.isLt.trans_le hn))]
    exact Claims.ZKMal.fibersEq_comp_emb (Cod := F128) (Fin.castLEEmb hn)
  exact h.comp (Claims.ZKMal.fibersEq_of_bijective ((recordWire 0).coins n).symm.bijective)

/-- A uniform coin vector's truncation to counts at most `65536` is uniform. -/
theorem fibersEq_truncL : ∀ L : List ℕ, (∀ c ∈ L, c ≤ 65536) → Claims.ZKMal.FibersEq (truncL L)
  | [], _ => fun _ _ => rfl
  | n :: L, h =>
    (Claims.ZKMal.fibersEq_of_bijective (Fin.consEquiv fun _ : Fin (L.length + 1) => Coin).symm.bijective).comp
      ((fibersEq_coinBits (h n (List.mem_cons_self ..))).prodMap
        (fibersEq_truncL L fun c hc => h c (List.mem_cons_of_mem _ hc)))

/-- An event of Core's live coins has the probability, over the deployed verifier's uniform coin vectors, of the event
at their truncation. -/
theorem pr_toLive {s : Setting} (hfit : CountsFit s) (E : Live s → Prop) :
    Claims.Pr E = Claims.Pr (fun r : Fin (answerCounts s).length → Coin => E (toLive s r)) :=
  (Claims.ZKMal.Pr_comp_fiber (toLive s) (fun b => fibersEq_truncL _ hfit b (Classical.arbitrary _)) E).symm

/-- The answer of repetition `q`'s first round. -/
def repAt (s : Setting) (q : ℕ) : ℕ := 1 + q * s.schedule.plan.length

/-- A repetition's round `f sch` after its PIOP rounds, at `t`'s `--zk` schedule; `0` where it has none. -/
def ligOff (s : Setting) (t : _root_.Flock.Stmt) (f : _root_.Flock.Schedule → ℕ) : ℕ :=
  match _root_.Flock.Zk.schedule t.wideLeaf t.m with
  | .ok (sch, _) => FlockComplete.piopRoundsZk s.spec t + f sch
  | .error _ => 0

theorem ligOff_eq {s : Setting} {t : _root_.Flock.Stmt} {sch : _root_.Flock.Schedule} {tp : ℕ}
    (h : _root_.Flock.Zk.schedule t.wideLeaf t.m = .ok (sch, tp)) (f : _root_.Flock.Schedule → ℕ) :
    ligOff s t f = FlockComplete.piopRoundsZk s.spec t + f sch := by
  unfold ligOff
  rw [h]

/-- The round of level 0's pair `ρ` in a repetition: Ligerito's round `k₀ + 2`, after the replay and the ring switch. -/
abbrev rhoOff (s : Setting) (t : _root_.Flock.Stmt) : ℕ := ligOff s t fun sch => sch.k0 + 2

/-- The round of the inner proof's `β` in a repetition: its round `2`, after Ligerito's `k₀ + 7 + 11·R` rounds. -/
abbrev betaOff (s : Setting) (t : _root_.Flock.Stmt) : ℕ :=
  ligOff s t fun sch => sch.k0 + 7 + 11 * (sch.levels.size - 1) + 2

/-- Repetition `q`'s zerocheck outer coins, the elements `i < m − 13` of its second round, hold a `1` in the answers
`A`. -/
def OuterIn (s : Setting) (t : _root_.Flock.Stmt) (A : ℕ → Hash.Msg) (q : ℕ) : Prop :=
  ∃ i < t.m - 13, i < countAt s (repAt s q + 1) ∧ FlockComplete.coinOf (A (repAt s q + 1)) i = 1

/-- Some zerocheck outer coin is one, where the verifier's `(1 + r)⁻¹` is `0`. -/
def OuterOneZk (s : Setting) (t : _root_.Flock.Stmt) (ω : Live s) : Prop :=
  ∃ q < 2, OuterIn s t (liveAnswers s ω) q

/-- Some repetition's inner-proof `β` is zero, at which the prover sends no `Y`. -/
def BetaZeroZk (s : Setting) (t : _root_.Flock.Stmt) (ω : Live s) : Prop :=
  ∃ q < 2, 0 < countAt s (repAt s q + betaOff s t) ∧ liveCoin s ω (repAt s q + betaOff s t) 0 = 0

/-- Some repetition's level-0 pair `ρ₀, ρ₁` is dependent. -/
def RhoDepZk (s : Setting) (t : _root_.Flock.Stmt) (ω : Live s) : Prop :=
  ∃ q < 2, 1 < countAt s (repAt s q + rhoOff s t) ∧ 1 < countAt s (repAt s q + rhoOff s t + 1) ∧
    liveCoin s ω (repAt s q + rhoOff s t) 0 * liveCoin s ω (repAt s q + rhoOff s t + 1) 1 +
      liveCoin s ω (repAt s q + rhoOff s t) 1 * liveCoin s ω (repAt s q + rhoOff s t + 1) 0 = 0

/-- The rounds the mask rank check reads hold its coins, at both repetitions: a decidable fact of the schedule. -/
def RankReads (s : Setting) (t : _root_.Flock.Stmt) : Prop :=
  FlockComplete.MaskRank.LayoutOk t ∧ repAt s 0 + (t.m + t.c.kLog) ≤ repAt s 1 ∧
    repAt s 1 + (t.m + t.c.kLog) ≤ (answerCounts s).length ∧
    ∀ q < 2, t.m - 13 ≤ countAt s (repAt s q + 1) ∧ (∀ j < t.m - 6, 0 < countAt s (repAt s q + 3 + j)) ∧
      ∀ j < t.c.kLog - 6, 0 < countAt s (repAt s q + (5 + (t.m - 6) + j))

/-- The mask slot's rank checks refuse: the claim points of both repetitions do not have full rank over the mask slot's
words. -/
def RankBadZk (s : Setting) (t : _root_.Flock.Stmt) (ω : Live s) : Prop :=
  FlockComplete.MaskRank.maskRankOk
    (FlockComplete.MaskRank.claimPoints t.m t.c.kLog (fun j e => liveCoin s ω (repAt s 0 + j) e) ++
      FlockComplete.MaskRank.claimPoints t.m t.c.kLog (fun j e => liveCoin s ω (repAt s 1 + j) e))
    (FlockSoundness.Discharge.Composed.maskWordsOf t) = false

/-- The live coins the honest masked prover is refused on. -/
def RefusedZk (s : Setting) (t : _root_.Flock.Stmt) (ω : Live s) : Prop :=
  OuterOneZk s t ω ∨ BetaZeroZk s t ω ∨ RhoDepZk s t ω ∨ RankBadZk s t ω

section Bound

variable {s : Setting} {t : _root_.Flock.Stmt}

theorem countAt_pos {j : ℕ} (h : 0 < countAt s j) : j < (answerCounts s).length := by
  by_contra hj
  simp [countAt, List.getD_eq_getElem?_getD, List.getElem?_eq_none (show (answerCounts s).length ≤ j by omega)] at h

/-- An outer coin of one has the chance it has in Flock's completeness, whose coins these are. -/
theorem pr_outer_le : Claims.Pr (OuterOneZk s t) ≤ 2 * ((t.m - 13 : ℕ) : ℝ) / 2 ^ 128 :=
  (Claims.Pr_mono fun ω ⟨q, hq, i, hi, _, h1⟩ => ⟨(q, i), List.mem_flatMap.2 ⟨q, List.mem_range.2 hq,
    List.mem_map.2 ⟨i, List.mem_range.2 hi, rfl⟩⟩, by
      rwa [show repAt s q + 1 = q * s.schedule.plan.length + 1 + 1 by unfold repAt; omega] at h1⟩).trans
    (pr_outerOne_le s t)

/-- An event at one round of either repetition has at most twice the chance `c` bounds at any round. -/
theorem pr_rep_le (a : ℕ) (E : ℕ → (Fin (answerCounts s).length → Coin) → Prop) {c : ℝ}
    (h : ∀ j, Claims.Pr (E j) ≤ c) : Claims.Pr (fun r => ∃ q < 2, E (repAt s q + a) r) ≤ 2 * c :=
  (Claims.Pr_mono fun _ ⟨q, hq, hE⟩ => ⟨_, List.mem_map.2 ⟨q, List.mem_range.2 hq, rfl⟩, hE⟩).trans
    (FlockComplete.pr_list_le E ((List.range 2).map fun q => repAt s q + a) c fun j _ => h j)

theorem pr_beta_le : Claims.Pr (fun r : Fin (answerCounts s).length → Coin => BetaZeroZk s t (toLive s r)) ≤
    2 * (1 / 2 ^ 128) := by
  refine le_trans (Claims.Pr_mono fun r ⟨q, hq, hc, h0⟩ => ?_)
    (pr_rep_le (betaOff s t) _ fun j => FlockComplete.pr_slot_eq_le j (by norm_num : 0 < 65536) 0)
  exact ⟨q, hq, countAt_pos hc, by rw [← liveCoin_toLive s r (countAt_pos hc) hc]; exact h0⟩

theorem pr_rho_le : Claims.Pr (fun r : Fin (answerCounts s).length → Coin => RhoDepZk s t (toLive s r)) ≤
    2 * (2 / 2 ^ 128) := by
  refine le_trans (Claims.Pr_mono fun r ⟨q, hq, hc0, hc1, hd⟩ => ?_)
    (pr_rep_le (rhoOff s t) (fun j r => FlockComplete.rhoDep r j) FlockComplete.pr_rho_le)
  have hk := countAt_pos (Nat.zero_lt_of_lt hc1)
  refine ⟨q, hq, hk, ?_⟩
  rwa [liveCoin_toLive s r (by omega) (Nat.zero_lt_of_lt hc0), liveCoin_toLive s r (by omega) hc0,
    liveCoin_toLive s r hk (Nat.zero_lt_of_lt hc1), liveCoin_toLive s r hk hc1] at hd

/-- The claim points read only the second round's first `m − 13` elements and the first element of each round from the
fourth to the `m + k_log − 6`-th. -/
theorem claimPoints_congr (m kLog : ℕ) {f g : ℕ → ℕ → F128}
    (h1 : ∀ i < m - 13, f 1 i = g 1 i) (h3 : ∀ j < m - 6, f (3 + j) 0 = g (3 + j) 0)
    (h5 : ∀ j < kLog - 6, f (5 + (m - 6) + j) 0 = g (5 + (m - 6) + j) 0) :
    FlockComplete.MaskRank.claimPoints m kLog f = FlockComplete.MaskRank.claimPoints m kLog g := by
  unfold FlockComplete.MaskRank.claimPoints
  have e1 : (Array.range (m - 6)).map (fun j => f (3 + j) 0) = (Array.range (m - 6)).map (fun j => g (3 + j) 0) :=
    Array.map_congr_left fun j hj => h3 j (Array.mem_range.1 hj)
  have e2 : (Array.range (kLog - 6)).map (fun j => f (5 + (m - 6) + j) 0) =
      (Array.range (kLog - 6)).map (fun j => g (5 + (m - 6) + j) 0) :=
    Array.map_congr_left fun j hj => h5 j (Array.mem_range.1 hj)
  have e3 : (Array.range (m - 13)).map (f 1) = (Array.range (m - 13)).map (g 1) :=
    Array.map_congr_left fun i hi => h1 i (Array.mem_range.1 hi)
  simp only [e1, e2, e3]

theorem pr_rank_le (hR : RankReads s t) : Claims.Pr (fun r : Fin (answerCounts s).length → Coin => RankBadZk s t (toLive s r)) ≤ (4 * t.m : ℝ) / 2 ^ 128 := by
  obtain ⟨hlay, hsep, hlen, hq⟩ := hR
  have hb := FlockComplete.MaskRank.maskRankBound t hlay (answerCounts s).length (repAt s 0) (repAt s 1) hsep
  refine le_trans (Claims.Pr_mono fun r hr => ?_) hb
  refine ⟨hlen, ?_⟩
  have hrep : ∀ q < 2, FlockComplete.MaskRank.claimPoints t.m t.c.kLog
      (fun j e => liveCoin s (toLive s r) (repAt s q + j) e) =
      FlockComplete.MaskRank.claimsAt t r (repAt s q) := by
    intro q hq'
    obtain ⟨c1, c3, c5⟩ := hq q hq'
    unfold FlockComplete.MaskRank.claimsAt
    refine claimPoints_congr _ _ (fun i hi => ?_) (fun j hj => ?_) (fun j hj => ?_)
    · have hc : i < countAt s (repAt s q + 1) := by omega
      exact liveCoin_toLive s r (countAt_pos (by omega)) hc
    · have hc := c3 j hj
      rw [← Nat.add_assoc]
      exact liveCoin_toLive s r (countAt_pos hc) (by rw [Nat.add_assoc] at hc ⊢; exact hc)
    · have hc := c5 j hj
      exact liveCoin_toLive s r (countAt_pos hc) hc
  have hbad := hr
  unfold RankBadZk at hbad
  rw [hrep 0 (by norm_num), hrep 1 (by norm_num)] at hbad
  unfold FlockComplete.MaskRank.MaskRankAt
  rw [hbad]
  exact Bool.false_ne_true

/-- The honest masked prover is refused with probability at most `δZk t` over the live coins. -/
theorem pr_refusedZk_le (hG : CountsFit s ∧ RankReads s t) : Claims.Pr (RefusedZk s t) ≤ δZk t := by
  have rest : Claims.Pr (fun ω => BetaZeroZk s t ω ∨ RhoDepZk s t ω ∨ RankBadZk s t ω) ≤
      2 * (1 / 2 ^ 128) + (2 * (2 / 2 ^ 128) + 4 * t.m / 2 ^ 128) := by
    rw [pr_toLive hG.1]
    refine le_trans (FlockComplete.Pr_or_le _ _) (add_le_add pr_beta_le ?_)
    exact le_trans (FlockComplete.Pr_or_le _ _) (add_le_add pr_rho_le (pr_rank_le hG.2))
  refine le_trans (FlockComplete.Pr_or_le _ _) (le_trans (add_le_add pr_outer_le rest) (le_of_eq ?_))
  unfold δZk
  push_cast
  ring

end Bound

section Plan

open FlockSoundness FlockSoundness.Refine FlockSoundness.Discharge

variable {s : Setting} {t : _root_.Flock.Stmt}

/-- A decidable property of a schedule holds at every schedule `Zk.schedule` returns, by computation at the sizes it
accepts. -/
theorem of_schedules (P : _root_.Flock.Schedule → Prop) [DecidablePred P]
    (h : ∀ (w : Bool) (k : Fin 11), (match _root_.Flock.Zk.schedule w (k.val + 25) with
      | .ok (sch, _) => decide (P sch)
      | .error _ => true) = true) {wide : Bool} {m : ℕ} {sch : _root_.Flock.Schedule} {tPad : ℕ}
    (hs : _root_.Flock.Zk.schedule wide m = .ok (sch, tPad)) : P sch := by
  obtain ⟨h1, h2⟩ := ZkHidden.schedule_range hs
  have := h wide ⟨m - 25, by omega⟩
  simpa only [show m - 25 + 25 = m by omega, hs, decide_eq_true_eq] using this

/-- The rounds of a masked repetition after its claims' ring switches: Ligerito's and the inner proof's. -/
def tailCoins (sch : _root_.Flock.Schedule) : Array ℕ :=
  _root_.Flock.ZkServer.Session.ligeritoCoins sch ++ #[1, _root_.Flock.ZkServer.Session.INNER_CONS, 1, _root_.Flock.Zk.Q]

set_option maxRecDepth 100000 in
/-- The tail's rounds each draw between one and `65536` elements; its length, and level 0's pair at its rounds `k₀ + 2`
and `k₀ + 3`. -/
theorem tail_ok {wide : Bool} {m : ℕ} {sch : _root_.Flock.Schedule} {tPad : ℕ}
    (hs : _root_.Flock.Zk.schedule wide m = .ok (sch, tPad)) :
    (∀ c ∈ tailCoins sch, 1 ≤ c ∧ c ≤ 65536) ∧
      (tailCoins sch).size = sch.k0 + 7 + 11 * (sch.levels.size - 1) + 4 ∧
      (tailCoins sch).getD (sch.k0 + 2) 0 = 2 ∧ (tailCoins sch).getD (sch.k0 + 3) 0 = 2 :=
  of_schedules (fun sch => (∀ c ∈ tailCoins sch, 1 ≤ c ∧ c ≤ 65536) ∧
    (tailCoins sch).size = sch.k0 + 7 + 11 * (sch.levels.size - 1) + 4 ∧
    (tailCoins sch).getD (sch.k0 + 2) 0 = 2 ∧ (tailCoins sch).getD (sch.k0 + 3) 0 = 2) (by decide +kernel) hs

/-- The plan of a masked repetition, no round dropped: the replay's rounds, seven coins a claim, the claims' batching
and the tail. -/
def planZk (t : _root_.Flock.Stmt) (sch : _root_.Flock.Schedule) (claims : ℕ) : List ℕ :=
  (_root_.Flock.ZkServer.Session.replayCoins t.m t.c.kLog).toList ++ (List.replicate claims 7 ++ claims :: (tailCoins sch).toList)

theorem replayCoins_toList (m kLog : ℕ) : (_root_.Flock.ZkServer.Session.replayCoins m kLog).toList =
    [6, m - 13, 1] ++ (List.replicate (m - 6) 1 ++ ([1, 1] ++ (List.replicate (kLog - 6) 1 ++ [1]))) := by
  simp [_root_.Flock.ZkServer.Session.replayCoins]

/-- A repetition's deployed rounds are the plan's. -/
theorem repRounds_eq {sch : _root_.Flock.Schedule} {tPad : ℕ}
    (hs : _root_.Flock.Zk.schedule t.wideLeaf t.m = .ok (sch, tPad))
    (hplan : s.schedule.plan = planZk t sch (2 + s.spec.points * t.regions.size)) :
    FlockDeploy.repRounds true s.spec t = s.schedule.plan.length := by
  obtain ⟨h1, -⟩ := ZkHidden.schedule_range hs
  rw [hplan]
  simp only [FlockDeploy.repRounds, hs, ↓reduceIte, planZk, replayCoins_toList, List.length_append, List.length_cons,
    List.length_nil, List.length_replicate, Array.length_toList, (tail_ok hs).2.1]
  omega

/-- No round of the masked plan draws no coins. -/
theorem planZk_ne_zero {t : _root_.Flock.Stmt} {sch : _root_.Flock.Schedule} {tPad claims : ℕ}
    (hs : _root_.Flock.Zk.schedule t.wideLeaf t.m = .ok (sch, tPad)) (hc : 0 < claims) :
    ∀ c ∈ planZk t sch claims, c ≠ 0 := by
  obtain ⟨h1, h2⟩ := ZkHidden.schedule_range hs
  intro c hc'
  simp only [planZk, replayCoins_toList, List.mem_append, List.mem_cons, List.mem_replicate, List.not_mem_nil,
    or_false, Array.mem_toList_iff] at hc'
  rcases hc' with ((h | h | h) | h | (h | h) | h | h) | h | h | h
  all_goals first
    | omega
    | exact Nat.one_le_iff_ne_zero.1 ((tail_ok hs).1 c h).1

theorem repCoins_ok {t : _root_.Flock.Stmt} {claims : ℕ} {plan : Array ℕ} (hc : 0 < claims)
    (h : _root_.Flock.ZkServer.Session.repCoins t.wideLeaf t.m t.c.kLog claims = .ok plan) :
    ∃ sch tPad, _root_.Flock.Zk.schedule t.wideLeaf t.m = .ok (sch, tPad) ∧ plan.toList = planZk t sch claims := by
  unfold _root_.Flock.ZkServer.Session.repCoins at h
  obtain ⟨⟨sch, tPad⟩, hs, h⟩ := ebind_ok h
  refine ⟨sch, tPad, hs, ?_⟩
  obtain rfl := Except.ok.inj h
  have e : (_root_.Flock.ZkServer.Session.replayCoins t.m t.c.kLog ++ Array.replicate claims 7 ++ #[claims] ++
      _root_.Flock.ZkServer.Session.ligeritoCoins sch ++
      #[1, _root_.Flock.ZkServer.Session.INNER_CONS, 1, _root_.Flock.Zk.Q]).toList = planZk t sch claims := by
    simp [planZk, tailCoins]
  rw [Array.toList_filter, e, List.filter_eq_self]
  intro c hc'
  simpa using planZk_ne_zero hs hc c hc'

/-- A context has a size from 25 to 35, and its plan is `planZk` at its statement's schedule. -/
theorem CtxZ.plan (hc : CtxZ s t) :
    ∃ sch tPad, _root_.Flock.Zk.schedule t.wideLeaf t.m = .ok (sch, tPad) ∧ 25 ≤ t.m ∧ t.m ≤ 35 ∧
      s.schedule.plan = planZk t sch (2 + s.spec.points * t.regions.size) := by
  obtain ⟨_, _, _, h⟩ := hc.built
  obtain ⟨t', rounds, hs, -, -, hr, hp, -⟩ := settingWith_ok Verity.Flock.Masked.ops h
  obtain rfl : t' = t := (Prod.mk.inj (Except.ok.inj (hs.symm.trans hc.setup))).2
  change Verity.Flock.Masked.repRounds t' _ = _ at hr
  unfold Verity.Flock.Masked.repRounds at hr
  cases hc : _root_.Flock.ZkServer.Session.repCoins t'.wideLeaf t'.m t'.c.kLog (2 + s.spec.points * t'.regions.size) with
  | error e => rw [hc] at hr; cases hr
  | ok plan =>
    rw [hc] at hr
    obtain rfl := Option.some.inj hr
    obtain ⟨sch, tPad, h1, h4⟩ := repCoins_ok (by omega) hc
    obtain ⟨h2, h3⟩ := ZkHidden.schedule_range h1
    refine ⟨sch, tPad, h1, h2, h3, ?_⟩
    rw [hp, Array.map_map, Array.toList_filter, Array.toList_map]
    show List.filter _ (plan.toList.map id) = _
    rw [List.map_id, h4, List.filter_eq_self]
    intro c hc'
    simpa using planZk_ne_zero h1 (by omega) c hc'

theorem answerCounts_eq (s : Setting) :
    answerCounts s = 2 * s.spec.mPts :: (s.schedule.plan ++ s.schedule.plan) := by
  simp [answerCounts, rounds, Function.comp_def]

/-- A repetition's round `k` draws the plan's `k`-th count. -/
theorem countAt_rep {q : ℕ} (hq : q < 2) {k : ℕ} (hk : k < s.schedule.plan.length) :
    countAt s (repAt s q + k) = s.schedule.plan.getD k 0 := by
  unfold countAt repAt
  rw [answerCounts_eq, show 1 + q * s.schedule.plan.length + k = (q * s.schedule.plan.length + k) + 1 by omega,
    List.getD_cons_succ]
  interval_cases q
  · rw [Nat.zero_mul, Nat.zero_add, List.getD_append _ _ _ _ hk]
  · rw [Nat.one_mul, List.getD_append_right _ _ _ _ (by omega), Nat.add_sub_cancel_left]

/-- The guards of `pr_refusedZk_le` hold at every context. -/
theorem CtxZ.guards (hc : CtxZ s t) : CountsFit s ∧ RankReads s t := by
  obtain ⟨sch, tPad, hs, h1, h2, hp⟩ := hc.plan
  obtain ⟨h5, h6, -⟩ := tail_ok hs
  have hspec := hc.spec_eq
  have S := Hidden.setupHidden_spec' hc.hidden
  obtain ⟨hk, hR, hm⟩ := (_root_.Flock.checkInRange_ok _ _ _).1 S.inRange
  have hpts : s.spec.points = 2 := by rw [hspec]; rfl
  have hmp : s.spec.mPts ≤ 64 := by
    rw [hspec]
    show t.mPts ≤ 64
    rw [S.mPts]
    exact hm
  rw [hpts] at hp
  have hk6 : 6 ≤ t.c.kLog := hc.wf.1.hk6
  have hlen : t.m + t.c.kLog ≤ s.schedule.plan.length := by
    rw [hp]
    simp only [planZk, replayCoins_toList, List.length_append, List.length_cons, List.length_replicate, List.length_nil,
      Array.length_toList]
    omega
  refine ⟨?_, ⟨(masked_setupHidden hc.plain hc.one hc.setup).2.2, S.m,
    FlockComplete.MaskRank.hmOut_parseCommit_mask S.parse⟩, ?_, ?_, fun q hq => ⟨?_, ?_, ?_⟩⟩
  · intro c hc'
    rw [answerCounts_eq, List.mem_cons, List.mem_append, or_self, hp] at hc'
    simp only [planZk, replayCoins_toList, List.mem_append, List.mem_cons, List.mem_replicate, List.not_mem_nil,
      or_false, Array.mem_toList_iff] at hc'
    rcases hc' with h | ((h | h | h) | h | (h | h) | h | h) | h | h | h
    all_goals first
      | omega
      | exact (h5 c h).2
  · unfold repAt; omega
  · rw [answerCounts_eq]
    unfold repAt
    simp only [List.length_cons, List.length_append]
    omega
  · rw [countAt_rep hq (by omega), hp]
    simp [planZk, replayCoins_toList]
  · intro j hj
    rw [Nat.add_assoc, countAt_rep hq (by omega), hp]
    simp only [planZk, replayCoins_toList, List.append_assoc]
    rw [List.getD_append_right _ _ _ _ (by simp), List.getD_append _ _ _ _ (by simp; omega)]
    simp [List.getD_eq_getElem?_getD, hj]
  · intro j hj
    rw [countAt_rep hq (by omega), hp]
    simp only [planZk, replayCoins_toList, List.append_assoc]
    rw [List.getD_append_right _ _ _ _ (by simp; omega), List.getD_append_right _ _ _ _ (by simp; omega),
      List.getD_append_right _ _ _ _ (by simp; omega), List.getD_append _ _ _ _ (by simp; omega)]
    simp only [List.length_cons, List.length_nil, List.length_replicate, List.getD_eq_getElem?_getD]
    rw [List.getElem?_replicate, ite_eq_left (by omega)]
    simp

end Plan

/-- A fitted masked setting is a context at the statement its setup returns. -/
theorem CtxZ.at_fitted {p : Plain.Profile} {sample : Lean.Json} {s : Setting} {t : _root_.Flock.Stmt}
    (h : Verity.Flock.Masked.fitted p sample = .ok s) (hT : FlockTags s.profile.files.tags)
    (hc : s.profile.files.count ≤ 1) (ht : Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t)) : CtxZ s t :=
  let ⟨_, hset, _⟩ := settingWith_of_fitted Verity.Flock.Masked.ops h
  ⟨⟨_, _, _, hset⟩, hT, hc, ht⟩

/-- A fitted masked setting has a context. -/
theorem CtxZ.of_fitted {p : Plain.Profile} {sample : Lean.Json} {s : Setting}
    (h : Verity.Flock.Masked.fitted p sample = .ok s) (hT : FlockTags s.profile.files.tags)
    (hc : s.profile.files.count ≤ 1) : ∃ t, CtxZ s t :=
  let ⟨_, _, _, _, t, ht, _⟩ := settingWith_of_fitted Verity.Flock.Masked.ops h
  ⟨t, .at_fitted h hT hc ht⟩

end FlockArgument.Masked
