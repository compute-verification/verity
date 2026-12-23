import Proofs.Flock.Argument.Complete.Conditions
import Proofs.Flock.Claims.Complete.Zk.Sim
import Proofs.Flock.Claims.Complete.Zk.Coins
import Proofs.Flock.Claims.Complete.Zk.RankDeployed
import Proofs.Flock.Claims.Complete.Zk.Layout
import Proofs.Flock.Argument.Masked.Setup
import evidence.Constructions.Flock.Zk

/-!
# Completeness of the masked argument at Core's run

The masked (`--zk`) Flock argument as Core's rounds run it (`Rounds.Protocol.interact (Masked.protocol s)`), at a setting
`Masked.fitted` builds.

* `honestReplyZk`: the honest masked reply function, `honestReplyWith` at the deployed pure masked session
  `FlockComplete.sessionSZk` on the masked tape `FlockComplete.TapeZk`.
* `RefusedZk`: the live coins the honest masked prover is refused on, read off Core's coins (`liveCoin`, the element
  of an answer the session reads): a zerocheck outer coin one, an inner-proof `β` zero, level 0's pair `ρ` dependent, or
  the mask slot's rank checks refusing; the deployed `FlockComplete.BadZk` at Core's coins.
* `pr_refusedZk_le`: **its probability is at most `δZk t`**, proved. The live coins are the deployed verifier's coin
  vectors truncated to the coins Core draws (`toLive`, of fibres of one size: `pr_toLive`), so each term is the deployed
  one (`pr_slot_le`, `pr_slot_eq_le`, `pr_rho_le`, the mask-rank bound `MaskRank.maskRankBound`).
* `refusedZk_guards`: what that bound takes of the setting (`CountsFit`, `RankReads`) holds at every one `Masked.fitted`
  builds, from the plan's form (`plan_of_setting`) and the setup's layout.
* `MaskedAcceptsOff`: **open**. At every live coin vector outside `RefusedZk`, Core's run against the honest masked
  replies is accepted.
* `complete_of_masked_fitted`: `CompleteOfMaskedFitted` from `MaskedAcceptsOff`.
-/

set_option autoImplicit false

namespace FlockArgument.Masked

open Verity Verity.Flock Verity.Flock.Argument FlockArgument FlockDeploy
open Rounds (Message History)
open _root_.Flock (F128)

/-! ## The honest masked prover -/

/-- **The honest masked reply function** for the setting `s` and its statement `t`, on the witness `w`, the nonce `ρ.1`
and the masked tape `ρ.2`: `honestReplyWith` at the deployed pure masked session `FlockComplete.sessionSZk` (the program
`sessionPZk` of `flock-circuit --zk`, answered by `answers xs`). Its sends are the link message, then each round's body,
the pads root inside the first round's; it stops (sends nothing) at coins its rank check or inner proof refuses, so the run
is not accepted there. -/
def honestReplyZk (H : Hash.Msg → Hash.Msg) (s : Setting) (t : _root_.Flock.Stmt) (w : Claims.Flock.Wit)
    (ρ : ByteArray × FlockComplete.TapeZk) : Rounds.Reply Ask :=
  honestReplyWith (fun A => FlockComplete.sessionSZk H A s.spec #[t] w ρ.2) s ρ.1

/-- **What `Masked.verify` checks of a setting that `Masked.setup` does not**: `Served`'s fields at the masked tags and
`zk := true`, and the two checks the masked verifier adds: the port roots' (`PortRoots.checkOf`) and the files' form
(`KsScope.checkOf`). -/
structure ServedZk (s : Setting) : Prop where
  scope : _root_.Flock.ProvedScope.checkOf
    (_root_.Flock.ProvedScope.circuitOf (Verity.Flock.Masked.tags s.profile.files) s.profile.files.circuitFile
      s.profile.files.tables) (Verity.Flock.Masked.tags s.profile.files) true s.profile.files.publicFile
    s.profile.files.count false false = .ok ()
  held : _root_.Flock.ProvedScope.programHeld s.profile.files.program = .ok ()
  bound : _root_.Flock.ProvedScope.programBound
    (_root_.Flock.ProvedScope.circuitOf (Verity.Flock.Masked.tags s.profile.files) s.profile.files.circuitFile
      s.profile.files.tables)
    (s.profile.files.program.map _root_.Flock.ProvedScope.programDigest) = .ok ()
  version : _root_.Flock.ProvedScope.versionWhy (Verity.Flock.Masked.tags s.profile.files) = none
  ports : _root_.Flock.PortRoots.checkOf
    (_root_.Flock.ProvedScope.circuitOf (Verity.Flock.Masked.tags s.profile.files) s.profile.files.circuitFile
      s.profile.files.tables) (Verity.Flock.Masked.tags s.profile.files) s.profile.files.publicFile = .ok ()
  /-- The files are in the form the sampled audit covers: `KsScope.checkOf`, which `verify --zk` runs after its kernel. -/
  form : _root_.Flock.KsScope.checkOf
    (_root_.Flock.ProvedScope.circuitOf (Verity.Flock.Masked.tags s.profile.files) s.profile.files.circuitFile
      s.profile.files.tables) (Verity.Flock.Masked.tags s.profile.files) s.profile.files.publicFile
    s.profile.files.count (some (_root_.Flock.norm s.sample)) = .ok ()
  table : Printable s.profile.files.tags.table
  domain : Printable (Verity.Flock.Masked.tags s.profile.files).domainPrefix
  sample : PrintableJson s.sample

/-- **The masked completeness error at one table** of `t.m` variables, over `2^128`: `2·(m − 13)` zerocheck outer coins
equal to one (two repetitions); `2` inner-proof coins `β = 0`; `2·2` for level 0's pair coins `ρ` (two repetitions, two
each); `4·m` for the table's mask-rank checks. At `m ≥ 13` it is `(6m − 20)/2^128`. -/
noncomputable def δZk (t : _root_.Flock.Stmt) : ℝ :=
  ((2 * (t.m - 13) + 2 + 2 * 2 + 4 * t.m : ℕ) : ℝ) / 2 ^ 128

/-! ## Core's coins as the deployed verifier's -/

/-- **The coin counts of Core's answers**: the link points' `2·mPts` elements, then each round's. `Live s` is
`CoinBits (answerCounts s)`. -/
def answerCounts (s : Setting) : List ℕ := 2 * s.spec.mPts :: (rounds s).map (·.2)

/-- The coins an answer draws, `0` past the last. -/
def countAt (s : Setting) (j : ℕ) : ℕ := (answerCounts s).getD j 0

/-- **Element `e` of answer `j`**, as the honest session reads it (`liveAnswers`, `FlockComplete.coinOf`). -/
def liveCoin (s : Setting) (ω : Live s) (j e : ℕ) : F128 := FlockComplete.coinOf (liveAnswers s ω j) e

/-- An element of the field as the executable's word. -/
def wordOf (x : FlockLevel3.GF128) : F128 := x

/-- The first `n` elements of a deployed coin, as Core's bits (`recordWire`'s encoding). -/
noncomputable def coinBits (n : ℕ) (c : Coin) : Fin (128 * n) → Bool :=
  ((recordWire 0).coins n).symm fun i => FlockLevel3.GF128.of (c.at i.val)

/-- **A deployed coin vector truncated to the counts `L`**: answer `j` the first `L[j]` elements of coin `j`. -/
noncomputable def truncL : (L : List ℕ) → (Fin L.length → Coin) → CoinBits L
  | [], _ => ()
  | n :: L, r => (coinBits n (r 0), truncL L (Fin.tail r))

/-- The answer `j` of Core's bits of the counts `L`. -/
def CoinBits.msg : (L : List ℕ) → CoinBits L → ℕ → Option Message
  | [], _, _ => none
  | _ :: _, b, 0 => some (List.ofFn b.1)
  | _ :: L, b, j + 1 => CoinBits.msg L b.2 j

/-- **The deployed coin vector `r` read as Core's live coins**: each answer the first elements of its coin. -/
noncomputable def toLive (s : Setting) (r : Fin (answerCounts s).length → Coin) : Live s := truncL (answerCounts s) r

theorem message_eq_msg : ∀ (L : List (Fin 2 × ℕ)) (ω : RoundCoins L) (j : ℕ),
    RoundCoins.message L ω j = CoinBits.msg (L.map (·.2)) ω j
  | [], _, _ => rfl
  | _ :: _, _, 0 => rfl
  | _ :: L, ω, j + 1 => message_eq_msg L ω.2 j

theorem liveAnswers_eq (s : Setting) (ω : Live s) (j : ℕ) :
    liveAnswers s ω j = Claims.toMsg (bytesOf (CoinBits.msg (answerCounts s) ω j)) := by
  cases j with
  | zero => rfl
  | succ j => exact congrArg (fun m => Claims.toMsg (bytesOf m)) (message_eq_msg (rounds s) ω.2 j)

theorem coinRead_coinBits (n : ℕ) (c : Coin) {e : ℕ} (he : e < n) :
    coinRead (some (List.ofFn (coinBits n c))) e = c.at e := by
  have h := coinRead_ofFn 0 n (coinBits n c) ⟨e, he⟩
  rw [coinBits, Equiv.apply_symm_apply] at h
  exact h

theorem coinRead_truncL : ∀ (L : List ℕ) (r : Fin L.length → Coin) (j : ℕ) (hj : j < L.length) {e : ℕ},
    e < L[j] → coinRead (CoinBits.msg L (truncL L r) j) e = (r ⟨j, hj⟩).at e
  | [], _, _, hj, _, _ => absurd hj (Nat.not_lt_zero _)
  | n :: _, r, 0, _, _, he => coinRead_coinBits n (r 0) he
  | _ :: L, r, j + 1, hj, _, he => coinRead_truncL L (Fin.tail r) j (by simpa using hj) he

/-- **Core reads a deployed coin vector's elements**: where `j` is an answer and `e` one of its coins, element `e` of
answer `j` of `toLive s r` is element `e` of coin `j`. -/
theorem liveCoin_toLive (s : Setting) (r : Fin (answerCounts s).length → Coin) {j e : ℕ}
    (hj : j < (answerCounts s).length) (he : e < countAt s j) :
    liveCoin s (toLive s r) j e = (Claims.coinSeq r j).at e := by
  have he' : e < (answerCounts s)[j] := by
    simpa [countAt, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hj] using he
  unfold liveCoin
  rw [liveAnswers_eq]
  refine (coinRead_truncL (answerCounts s) r j hj he').trans ?_
  simp [Claims.coinSeq, hj]

/-! ## The truncation keeps the uniform law -/

/-- The elements of a coin the truncation to `n` drops. -/
abbrev Dropped (n : ℕ) : Type := Fin (65536 - n) → FlockLevel3.GF128

/-- **A coin is its first `n` elements and the rest**, for `n ≤ 65536`. -/
noncomputable def splitCoin (n : ℕ) (hn : n ≤ 65536) : Coin ≃ (Fin (128 * n) → Bool) × Dropped n where
  toFun c := (coinBits n c, fun k => FlockLevel3.GF128.of (c ⟨n + k.val, by omega⟩))
  invFun p i := wordOf (if h : i.val < n then (recordWire 0).coins n p.1 ⟨i.val, h⟩ else p.2 ⟨i.val - n, by omega⟩)
  left_inv c := by
    funext i
    by_cases h : i.val < n
    · simp only [wordOf, h, ↓reduceDIte, coinBits, Equiv.apply_symm_apply]
      simp [FlockLevel3.GF128.of, Coin.at, i.isLt]
    · simp only [wordOf, h, ↓reduceDIte]
      simp only [FlockLevel3.GF128.of]
      congr 1
      exact Fin.ext (by simp; omega)
  right_inv p := by
    obtain ⟨b, d⟩ := p
    refine Prod.ext ?_ ?_
    · show ((recordWire 0).coins n).symm _ = b
      rw [Equiv.symm_apply_eq]
      funext i
      have hi : i.val < 65536 := by omega
      simp [Coin.at, hi, i.isLt, wordOf, FlockLevel3.GF128.of]
    · funext k
      simp only [wordOf, FlockLevel3.GF128.of, show ¬ (n + k.val < n) by omega, ↓reduceDIte]
      congr 1
      exact Fin.ext (by simp)

/-- What `truncL` drops of a coin vector. -/
def DroppedL : List ℕ → Type
  | [] => Unit
  | n :: L => Dropped n × DroppedL L

instance DroppedL.instFintype : (L : List ℕ) → Fintype (DroppedL L)
  | [] => inferInstanceAs (Fintype Unit)
  | n :: L => haveI := DroppedL.instFintype L; inferInstanceAs (Fintype (Dropped n × DroppedL L))

instance DroppedL.instNonempty : (L : List ℕ) → Nonempty (DroppedL L)
  | [] => ⟨()⟩
  | _ :: L => let ⟨x⟩ := DroppedL.instNonempty L; ⟨(fun _ => 0, x)⟩

/-- **A coin vector is its truncation to the counts `L` and what that drops**, for counts at most `65536`. -/
noncomputable def splitL : (L : List ℕ) → (∀ c ∈ L, c ≤ 65536) → (Fin L.length → Coin) ≃ CoinBits L × DroppedL L
  | [], _ =>
    { toFun := fun _ => ((), ())
      invFun := fun _ => finZeroElim
      left_inv := fun _ => funext fun i => i.elim0
      right_inv := fun _ => rfl }
  | n :: L, h =>
    (Fin.consEquiv fun _ : Fin (L.length + 1) => Coin).symm.trans <|
      ((splitCoin n (h n (List.mem_cons_self ..))).prodCongr
        (splitL L fun c hc => h c (List.mem_cons_of_mem _ hc))).trans (Equiv.prodProdProdComm _ _ _ _)

theorem splitL_fst : ∀ (L : List ℕ) (h : ∀ c ∈ L, c ≤ 65536) (r : Fin L.length → Coin),
    (splitL L h r).1 = truncL L r
  | [], _, _ => rfl
  | n :: L, h, r => by
    show (coinBits n (r 0), (splitL L _ (Fin.tail r)).1) = (coinBits n (r 0), truncL L (Fin.tail r))
    rw [splitL_fst L]

/-- **Core's live coins draw at most a deployed coin per answer.** -/
def CountsFit (s : Setting) : Prop := ∀ c ∈ answerCounts s, c ≤ 65536

/-- **The live coins are the deployed coin vectors in law**: where every answer draws at most `65536` elements, an
event of Core's live coins has the probability, over the deployed verifier's uniform coin vectors, of the event at their
truncation. -/
theorem pr_toLive {s : Setting} (hfit : CountsFit s) (E : Live s → Prop) :
    Claims.Pr E = Claims.Pr (fun r : Fin (answerCounts s).length → Coin => E (toLive s r)) := by
  have e1 : Claims.Pr (fun r : Fin (answerCounts s).length → Coin => E (toLive s r)) =
      Claims.Pr (fun p : CoinBits (answerCounts s) × DroppedL (answerCounts s) => E p.1) := by
    refine Eq.trans ?_ (FlockComplete.Pr_equiv (splitL (answerCounts s) hfit) (fun p => E p.1))
    congr 1
    funext r
    exact congrArg E (splitL_fst (answerCounts s) hfit r).symm
  rw [e1]
  exact (Claims.Pr_fst (α := CoinBits (answerCounts s)) (β := DroppedL (answerCounts s)) E).symm

/-! ## The refused coins -/

/-- The answer of repetition `q`'s first round. -/
def repAt (s : Setting) (q : ℕ) : ℕ := 1 + q * s.schedule.plan.length

/-- Level 0's pair `ρ` in a repetition: Ligerito's round `k₀ + 2`, after the replay and the ring switch. -/
def rhoOff (s : Setting) (t : _root_.Flock.Stmt) : Option ℕ :=
  match _root_.Flock.Zk.schedule t.wideLeaf t.m with
  | .ok (sch, _) => some (FlockComplete.piopRoundsZk s.spec t + (sch.k0 + 2))
  | .error _ => none

/-- The inner proof's `β` in a repetition: its round `2`, after Ligerito's `k₀ + 7 + 11·R` rounds. -/
def betaOff (s : Setting) (t : _root_.Flock.Stmt) : Option ℕ :=
  match _root_.Flock.Zk.schedule t.wideLeaf t.m with
  | .ok (sch, _) => some (FlockComplete.piopRoundsZk s.spec t + (sch.k0 + 7 + 11 * (sch.levels.size - 1)) + 2)
  | .error _ => none

/-- **A zerocheck outer coin is one** (the verifier's `(1 + r)⁻¹` is `0`): element `i < m − 13` of repetition `q`'s
second round. -/
def OuterOneZk (s : Setting) (t : _root_.Flock.Stmt) (ω : Live s) : Prop :=
  ∃ q < 2, ∃ i < t.m - 13, i < countAt s (repAt s q + 1) ∧ liveCoin s ω (repAt s q + 1) i = 1

/-- **An inner-proof `β` is zero**, at which the prover sends no `Y`. -/
def BetaZeroZk (s : Setting) (t : _root_.Flock.Stmt) (ω : Live s) : Prop :=
  ∃ q < 2, ∃ b, betaOff s t = some b ∧ repAt s q + b < (answerCounts s).length ∧ 0 < countAt s (repAt s q + b) ∧
    liveCoin s ω (repAt s q + b) 0 = 0

/-- **Level 0's pair `ρ₀, ρ₁` is dependent** (`FlockComplete.rhoDep` at Core's coins). -/
def RhoDepZk (s : Setting) (t : _root_.Flock.Stmt) (ω : Live s) : Prop :=
  ∃ q < 2, ∃ a, rhoOff s t = some a ∧ repAt s q + a + 1 < (answerCounts s).length ∧
    1 < countAt s (repAt s q + a) ∧ 1 < countAt s (repAt s q + a + 1) ∧
    liveCoin s ω (repAt s q + a) 0 * liveCoin s ω (repAt s q + a + 1) 1 +
      liveCoin s ω (repAt s q + a) 1 * liveCoin s ω (repAt s q + a + 1) 0 = 0

/-- **The rounds the rank check reads hold its coins**, at both repetitions: the second round's `m − 13` outer coins and
one coin at each of the `m − 6` rounds from the fourth and the `k_log − 6` from `m − 1`, both repetitions' first
`m + k_log` rounds within the run, repetition `1`'s after repetition `0`'s, and the layout the rank bound reads
(`MaskRank.LayoutOk`). Decidable, and a fact of the schedule. -/
def RankReads (s : Setting) (t : _root_.Flock.Stmt) : Prop :=
  FlockComplete.MaskRank.LayoutOk t ∧ repAt s 0 + (t.m + t.c.kLog) ≤ repAt s 1 ∧
    repAt s 1 + (t.m + t.c.kLog) ≤ (answerCounts s).length ∧
    ∀ q < 2, t.m - 13 ≤ countAt s (repAt s q + 1) ∧ (∀ j < t.m - 6, 0 < countAt s (repAt s q + 3 + j)) ∧
      ∀ j < t.c.kLog - 6, 0 < countAt s (repAt s q + (5 + (t.m - 6) + j))

/-- **The mask slot's rank checks refuse** at Core's coins: the four claim points both repetitions' rounds give
(`MaskRank.claimPoints`) do not have full rank over the mask slot's words. -/
def RankBadZk (s : Setting) (t : _root_.Flock.Stmt) (ω : Live s) : Prop :=
  FlockComplete.MaskRank.maskRankOk
    (FlockComplete.MaskRank.claimPoints t.m t.c.kLog (fun j e => liveCoin s ω (repAt s 0 + j) e) ++
      FlockComplete.MaskRank.claimPoints t.m t.c.kLog (fun j e => liveCoin s ω (repAt s 1 + j) e))
    (FlockSoundness.Discharge.Composed.maskWordsOf t) = false

/-- **The live coins the honest masked prover is refused on**: a zerocheck outer
coin one, an inner-proof `β` zero, level 0's pair dependent, or the rank checks refusing. -/
def RefusedZk (s : Setting) (t : _root_.Flock.Stmt) (ω : Live s) : Prop :=
  OuterOneZk s t ω ∨ BetaZeroZk s t ω ∨ RhoDepZk s t ω ∨ RankBadZk s t ω

/-! ## Their probability -/

section Bound

variable {s : Setting} {t : _root_.Flock.Stmt}

theorem countAt_pos {j : ℕ} (h : 0 < countAt s j) : j < (answerCounts s).length := by
  by_contra hj
  simp [countAt, List.getD_eq_getElem?_getD, List.getElem?_eq_none (show (answerCounts s).length ≤ j by omega)] at h

theorem pr_outer_le : Claims.Pr (fun r : Fin (answerCounts s).length → Coin => OuterOneZk s t (toLive s r)) ≤
    ((2 * (t.m - 13) : ℕ) : ℝ) / 2 ^ 128 := by
  let L := (List.range 2).flatMap fun q => (List.range (t.m - 13)).map fun i => (repAt s q + 1, i)
  have h := FlockComplete.pr_list_le (fun (p : ℕ × ℕ) (r : Fin (answerCounts s).length → Coin) => (Claims.coinSeq r p.1).at p.2 = 1) L
    (1 / 2 ^ 128) fun p _ => FlockComplete.pr_slot_le p.1 p.2
  refine le_trans (Claims.Pr_mono fun r hr => ?_) (le_of_le_of_eq h ?_)
  · obtain ⟨q, hq, i, hi, hc, h1⟩ := hr
    refine ⟨(repAt s q + 1, i), List.mem_flatMap.2 ⟨q, List.mem_range.2 hq, List.mem_map.2
      ⟨i, List.mem_range.2 hi, rfl⟩⟩, ?_⟩
    rw [← liveCoin_toLive s r (countAt_pos (by omega)) hc]
    exact h1
  · simp [L, List.length_flatMap]
    ring

theorem pr_beta_le : Claims.Pr (fun r : Fin (answerCounts s).length → Coin => BetaZeroZk s t (toLive s r)) ≤ 2 / 2 ^ 128 := by
  cases hb : betaOff s t with
  | none =>
    refine le_trans (le_of_eq (Claims.Pr_congr (q := fun _ => False) fun r => ?_)) (by rw [Claims.Pr_false]; positivity)
    simp [BetaZeroZk, hb]
  | some b =>
    let L := (List.range 2).map fun q => repAt s q + b
    have h := FlockComplete.pr_list_le (fun (j : ℕ) (r : Fin (answerCounts s).length → Coin) => j < (answerCounts s).length ∧ (Claims.coinSeq r j).at 0 = 0) L
      (1 / 2 ^ 128) fun j _ => FlockComplete.pr_slot_eq_le j (by norm_num) 0
    refine le_trans (Claims.Pr_mono fun r hr => ?_) (le_of_le_of_eq h ?_)
    · obtain ⟨q, hq, b', hb', hk, hc, h0⟩ := hr
      obtain rfl : b' = b := Option.some.inj (hb'.symm.trans hb)
      refine ⟨repAt s q + b', List.mem_map.2 ⟨q, List.mem_range.2 hq, rfl⟩, hk, ?_⟩
      rw [← liveCoin_toLive s r hk hc]
      exact h0
    · simp [L]
      ring

theorem pr_rho_le : Claims.Pr (fun r : Fin (answerCounts s).length → Coin => RhoDepZk s t (toLive s r)) ≤ 2 * (2 / 2 ^ 128) := by
  cases ha : rhoOff s t with
  | none =>
    refine le_trans (le_of_eq (Claims.Pr_congr (q := fun _ => False) fun r => ?_)) (by rw [Claims.Pr_false]; positivity)
    simp [RhoDepZk, ha]
  | some a =>
    let L := (List.range 2).map fun q => repAt s q + a
    have h := FlockComplete.pr_list_le (fun (j : ℕ) (r : Fin (answerCounts s).length → Coin) => FlockComplete.rhoDep r j) L
      (2 / 2 ^ 128) fun j _ => FlockComplete.pr_rho_le j
    refine le_trans (Claims.Pr_mono fun r hr => ?_) (le_of_le_of_eq h ?_)
    · obtain ⟨q, hq, a', ha', hk, hc0, hc1, hd⟩ := hr
      obtain rfl : a' = a := Option.some.inj (ha'.symm.trans ha)
      refine ⟨repAt s q + a', List.mem_map.2 ⟨q, List.mem_range.2 hq, rfl⟩, hk, ?_⟩
      rw [liveCoin_toLive s r (by omega) (by omega : 0 < countAt s (repAt s q + a')),
        liveCoin_toLive s r (by omega) (by omega : 1 < countAt s (repAt s q + a')),
        liveCoin_toLive s r hk (by omega : 0 < countAt s (repAt s q + a' + 1)),
        liveCoin_toLive s r hk hc1] at hd
      exact hd
    · simp [L]

/-- **The claim points read only the coins the rank check reads**: the second round's first `m − 13` elements and the
first element of each round from the fourth to the `m + k_log − 6`-th. -/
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

/-- **The honest masked prover is refused with probability at most `δZk t`** over Core's live coins, at a
setting whose counts fit and whose rounds the rank check reads (`refusedZk_guards`: every one `Masked.fitted` builds). -/
theorem pr_refusedZk_le (hG : CountsFit s ∧ RankReads s t) : Claims.Pr (RefusedZk s t) ≤ δZk t := by
  rw [pr_toLive hG.1]
  have ho := pr_outer_le (s := s) (t := t)
  have hb := pr_beta_le (s := s) (t := t)
  have hr := pr_rho_le (s := s) (t := t)
  have hm := pr_rank_le hG.2
  refine le_trans (FlockComplete.Pr_or_le _ _) (le_trans (add_le_add ho (FlockComplete.Pr_or_le _ _)) ?_)
  refine le_trans (add_le_add le_rfl (add_le_add hb (FlockComplete.Pr_or_le _ _))) ?_
  refine le_trans (add_le_add le_rfl (add_le_add le_rfl (add_le_add hr hm))) (le_of_eq ?_)
  unfold δZk
  push_cast
  ring

end Bound

/-! ## The plan of a masked setting -/

section Plan

open FlockSoundness FlockSoundness.Refine FlockSoundness.Discharge

variable {s : Setting} {t : _root_.Flock.Stmt}

/-- The rounds of a masked repetition after its claims' ring switches: Ligerito's and the inner proof's. -/
def tailCoins (sch : _root_.Flock.Schedule) : Array ℕ :=
  _root_.Flock.ZkServer.Session.ligeritoCoins sch ++ #[1, _root_.Flock.ZkServer.Session.INNER_CONS, 1, _root_.Flock.Zk.Q]

/-- The tail's rounds each draw between one and `65536` elements, and there are at least six. -/
def tailOk (wide : Bool) (m : ℕ) : Bool :=
  match _root_.Flock.Zk.schedule wide m with
  | .ok (sch, _) => (tailCoins sch).all (fun c => decide (1 ≤ c ∧ c ≤ 65536)) && decide (6 ≤ (tailCoins sch).size)
  | .error _ => true

set_option maxRecDepth 100000 in
theorem tailOk_all (wide : Bool) : ∀ m, 25 ≤ m → m ≤ 35 → tailOk wide m = true := by
  intro m h1 h2
  cases wide <;> interval_cases m <;> decide +kernel

/-- **The plan of a masked repetition**, no round dropped: the replay's rounds, seven coins a claim, the claims' batching
and the tail. -/
def planZk (t : _root_.Flock.Stmt) (sch : _root_.Flock.Schedule) (claims : ℕ) : List ℕ :=
  (_root_.Flock.ZkServer.Session.replayCoins t.m t.c.kLog).toList ++ (List.replicate claims 7 ++ claims :: (tailCoins sch).toList)

theorem replayCoins_toList (m kLog : ℕ) : (_root_.Flock.ZkServer.Session.replayCoins m kLog).toList =
    [6, m - 13, 1] ++ (List.replicate (m - 6) 1 ++ ([1, 1] ++ (List.replicate (kLog - 6) 1 ++ [1]))) := by
  simp [_root_.Flock.ZkServer.Session.replayCoins]

/-- **The tail's facts at a `--zk` schedule** (`tailOk`). -/
theorem tail_ok {wide : Bool} {m : ℕ} {sch : _root_.Flock.Schedule} {tPad : ℕ}
    (hs : _root_.Flock.Zk.schedule wide m = .ok (sch, tPad)) :
    (∀ c ∈ tailCoins sch, 1 ≤ c ∧ c ≤ 65536) ∧ 6 ≤ (tailCoins sch).size := by
  obtain ⟨h1, h2⟩ := ZkHidden.schedule_range hs
  have hT := tailOk_all wide m h1 h2
  simpa only [tailOk, hs, Bool.and_eq_true, decide_eq_true_eq, Array.all_eq_true_iff_forall_mem] using hT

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

/-- **What a built masked setting gives of its plan.** -/
theorem plan_of_setting {p : Verity.Flock.Plain.Profile} {sample : Lean.Json} {bound : ℕ}
    (h : Verity.Flock.Masked.setting p sample bound = .ok s)
    (ht : Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t)) :
    ∃ sch tPad, _root_.Flock.Zk.schedule t.wideLeaf t.m = .ok (sch, tPad) ∧
      s.schedule.plan = planZk t sch (2 + s.spec.points * t.regions.size) := by
  obtain ⟨t', rounds, hs, -, -, hr, hp, -⟩ := settingWith_ok Verity.Flock.Masked.ops h
  obtain rfl : t' = t := (Prod.mk.inj (Except.ok.inj (hs.symm.trans ht))).2
  change Verity.Flock.Masked.repRounds t' _ = _ at hr
  unfold Verity.Flock.Masked.repRounds at hr
  cases hc : _root_.Flock.ZkServer.Session.repCoins t'.wideLeaf t'.m t'.c.kLog (2 + s.spec.points * t'.regions.size) with
  | error e => rw [hc] at hr; cases hr
  | ok plan =>
    rw [hc] at hr
    obtain rfl := Option.some.inj hr
    obtain ⟨sch, tPad, h1, h4⟩ := repCoins_ok (by omega) hc
    refine ⟨sch, tPad, h1, ?_⟩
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

/-- **The guards of `RefusedZk` hold at every setting `Masked.fitted` builds** of the plain tag class and one table. -/
theorem refusedZk_guards {p : Verity.Flock.Plain.Profile} {sample : Lean.Json}
    (h : Verity.Flock.Masked.fitted p sample = .ok s) (hT : PlainTags s.profile.files.tags)
    (hc : s.profile.files.count ≤ 1) (ht : Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t)) :
    CountsFit s ∧ RankReads s t := by
  have hset : ∃ b, Verity.Flock.Masked.setting p sample b = .ok s := by
    unfold Verity.Flock.Masked.fitted fittedWith at h
    obtain ⟨⟨spec, t⟩, -, h⟩ := FlockSoundness.except_bind_ok h
    dsimp only at h
    split at h
    case isFalse => cases h
    exact ⟨_, h⟩
  obtain ⟨b, hset⟩ := hset
  obtain ⟨sch, tPad, hs, hp⟩ := plan_of_setting hset ht
  obtain ⟨h1, h2⟩ := ZkHidden.schedule_range hs
  obtain ⟨h5, h6⟩ := tail_ok hs
  obtain ⟨hst, hspec, hz⟩ := masked_setupHidden hT hc ht
  have S := Hidden.setupHidden_spec' hst
  obtain ⟨hk, hR, hm⟩ := (_root_.Flock.checkInRange_ok _ _ _).1 S.inRange
  have hpts : s.spec.points = 2 := by rw [hspec]; rfl
  have hmp : s.spec.mPts ≤ 64 := by
    rw [hspec]
    show t.mPts ≤ 64
    rw [S.mPts]
    exact hm
  rw [hpts] at hp
  have hk6 : 6 ≤ t.c.kLog := (HiddenExec.setupHidden_wf hst).1.hk6
  have hlen : t.m + t.c.kLog ≤ s.schedule.plan.length := by
    rw [hp]
    simp only [planZk, replayCoins_toList, List.length_append, List.length_cons, List.length_replicate, List.length_nil,
      Array.length_toList]
    omega
  refine ⟨?_, ⟨hz, S.m, FlockComplete.MaskRank.hmOut_parseCommit_mask S.parse⟩, ?_, ?_, fun q hq => ⟨?_, ?_, ?_⟩⟩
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

/-! ## Completeness -/

/-- **Completeness of the masked argument at Core's run, for a fitted masked session.** For a setting `Masked.fitted`
builds, at the plain profile's tag class and one table, served: on every witness that satisfies the statement `t`
`Masked.setup` returns (`Traced t`), at every nonce and masked tape and every first message of its turn's length, Core's
run of `Masked.protocol s` against `honestReplyZk sha512 s t` ends with the verdict one with probability at least
`1 − δZk t` over the live coins. Every refused coin vector is counted in `δZk`: a run where the prover stops is a run
that is not accepted. -/
def CompleteOfMaskedFitted : Prop :=
  ∀ {p : Plain.Profile} {sample : Lean.Json} {s : Setting}, Verity.Flock.Masked.fitted p sample = .ok s →
    PlainTags s.profile.files.tags → s.profile.files.count ≤ 1 → ServedZk s →
    ∃ t, Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t) ∧
      ∀ first : Message, first.length = 8 * 320 - 1 →
        RunCompleteWith Verity.Flock.Masked.ops s (Traced t) (honestReplyZk sha512 s t) first (δZk t)

/-- **Open: the honest masked prover is accepted at every coin vector outside `RefusedZk`.** At a setting
`Masked.fitted` builds, under `CompleteOfMaskedFitted`'s hypotheses, at the statement `t` `Masked.setup` returns, on every
witness satisfying it, every nonce and masked tape, every first message of its turn's length and every live coin vector
the honest prover is not refused on, Core's run of `Masked.protocol s` against `honestReplyZk sha512 s t` ends with the
verdict one.

Why it is open: it is the masked analogue of what `complete_of_setting` proves of the plain run from `Complete/Honest`
to `Complete/Assembly`: that the session at Core's answers returns and sends one body a round, that the record the
verifier writes from Core's messages decodes to the honest session's, and that `Masked.verify` accepts it. The deployed
masked verifier's completeness (`FlockComplete.complete_zk_of`, at the deployed record of `sessionPZk` and the deployed
coin vectors) reduces to the same pointwise acceptance outside `FlockComplete.BadZk`, of which `RefusedZk` is the
reading at Core's coins (`liveCoin_toLive`); the step to Core's run crosses the three differences `Complete/Reply.lean`
names (the link values, the nonce and the coin tree's root and key taken from Core's turns, the proof frames), for the
masked verifier and its tags. -/
def MaskedAcceptsOff : Prop :=
  ∀ {p : Plain.Profile} {sample : Lean.Json} {s : Setting}, Verity.Flock.Masked.fitted p sample = .ok s →
    PlainTags s.profile.files.tags → s.profile.files.count ≤ 1 → ServedZk s →
    ∀ t, Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t) →
      ∀ w, Traced t w → ∀ (ρ : ByteArray × FlockComplete.TapeZk) (first : Message), first.length = 8 * 320 - 1 →
        ∀ ω : Live s, ¬ RefusedZk s t ω → acceptsWith Verity.Flock.Masked.ops s (honestReplyZk sha512 s t w ρ) first ω

/-- **A fitted masked session sets up its statement**: `Masked.fitted` runs `Masked.setup` first, on its own profile and
sample. -/
theorem setup_of_fitted {p : Plain.Profile} {sample : Lean.Json} {s : Setting}
    (h : Verity.Flock.Masked.fitted p sample = .ok s) :
    ∃ t, Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t) := by
  unfold Verity.Flock.Masked.fitted fittedWith at h
  obtain ⟨⟨spec, t⟩, hs, h⟩ := FlockSoundness.except_bind_ok h
  dsimp only at h
  split at h
  case isFalse => cases h
  unfold settingWith at h
  obtain ⟨⟨spec', t'⟩, hs', h⟩ := FlockSoundness.except_bind_ok h
  obtain ⟨hello, -, h⟩ := FlockSoundness.except_bind_ok h
  split at h
  · obtain rfl := Except.ok.inj h
    exact ⟨t', hs'⟩
  · cases h

/-- **Completeness of the masked argument at Core's run, for a fitted masked session**, from `MaskedAcceptsOff`: the
coins the honest prover is refused on have probability at most `δZk t` (`pr_refusedZk_le`, proved), and off them the run
is accepted (`MaskedAcceptsOff`, open). -/
theorem complete_of_masked_fitted (hacc : MaskedAcceptsOff) : CompleteOfMaskedFitted := by
  intro p sample s h hT hc hV
  obtain ⟨t, hs⟩ := setup_of_fitted h
  exact ⟨t, hs, fun first hfirst => RunCompleteWith.of_refused (RefusedZk s t) (pr_refusedZk_le (refusedZk_guards h hT hc hs))
    fun w hw ρ ω hω => hacc h hT hc hV t hs w hw ρ first hfirst ω hω⟩

end FlockArgument.Masked
