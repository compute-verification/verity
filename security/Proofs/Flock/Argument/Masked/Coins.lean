import Proofs.Flock.Argument.Masked.Complete
import Proofs.Flock.Claims.Complete.ZkTables.Table

/-!
# Core's live coins as the deployed proof's good coins

The deployed masked completeness proves its repetitions over a vector of deployed coins (`FlockComplete.ZkTables`:
`CoinsT`, `MaskRankT`). `coinsR s ω` is Core's live coins as one: coin `j` holds answer `j`'s elements (`coinsR_at`), so
the honest session reads the same coins at either (`asks_live`).

* `coinsT_live`: outside `RefusedZk` each repetition's coins are good (`CoinsT`).
* `maskRankT_live`: and both rank checks pass (`MaskRankT`).
-/

set_option autoImplicit false

namespace FlockArgument.Masked

open Verity Verity.Flock.Argument FlockArgument FlockDeploy FlockComplete FlockComplete.ZkTables
open Rounds (Message)
open _root_.Flock (F128)

variable {s : Setting} {t : _root_.Flock.Stmt}

/-! ## The coins -/

/-- **Core's live coins as a vector of deployed coins**: coin `j` is answer `j`'s elements, and one coin more than the
answers, of zeros, for the deployed run's last message. -/
def coinsR (s : Setting) (ω : Live s) : Fin ((answerCounts s).length + 1) → Coin := fun j i => liveCoin s ω j i

/-- An element past a message's bytes reads zero. -/
theorem coinOf_past {b : ByteArray} {e : ℕ} (h : b.size ≤ 16 * e) : coinOf (Claims.toMsg b) e = 0 := by
  unfold coinOf
  rw [Claims.ofMsg_toMsg, JsonRT.u64OfLE_past _ _ h, JsonRT.u64OfLE_past _ _ (by omega)]
  rfl

theorem msg_size : ∀ (L : List ℕ) (ω : CoinBits L) (j : ℕ), (bytesOf (CoinBits.msg L ω j)).size = 16 * L.getD j 0
  | [], _, _ => rfl
  | n :: _, ω, 0 => by
    show (bytesOf (some (List.ofFn ω.1))).size = 16 * n
    exact bytesOf_size (by rw [List.length_ofFn]; ring)
  | _ :: L, ω, j + 1 => msg_size L ω.2 j

/-- An element past an answer's coins reads zero. -/
theorem liveCoin_past {ω : Live s} {j e : ℕ} (h : countAt s j ≤ e) : liveCoin s ω j e = 0 := by
  unfold liveCoin
  rw [liveAnswers_eq]
  exact coinOf_past ((msg_size (answerCounts s) ω j).trans_le (Nat.mul_le_mul_left 16 h))

/-- **Element `e` of coin `j` is element `e` of answer `j`**, where every answer fits a deployed coin. -/
theorem coinsR_at (hfit : CountsFit s) (ω : Live s) (j e : ℕ) :
    (Claims.coinSeq (coinsR s ω) j).at e = liveCoin s ω j e := by
  by_cases hj : j < (answerCounts s).length
  · by_cases he : e < 65536
    · simp [Claims.coinSeq, Nat.lt_succ_of_lt hj, Coin.at, he, coinsR]
    · rw [liveCoin_past]
      · simp [Coin.at, he]
      · have : countAt s j ≤ 65536 := by
          unfold countAt
          rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hj]
          exact hfit _ (List.getElem_mem hj)
        omega
  · have h0 : countAt s j ≤ e := by
      unfold countAt
      rw [List.getD_eq_getElem?_getD, List.getElem?_eq_none (by omega)]
      exact Nat.zero_le _
    rw [liveCoin_past h0]
    by_cases hj' : j < (answerCounts s).length + 1
    · by_cases he : e < 65536
      · simp only [Claims.coinSeq, hj', ↓reduceDIte, Coin.at, he, coinsR]
        exact liveCoin_past h0
      · simp [Coin.at, he]
    · simp only [Claims.coinSeq, hj', ↓reduceDIte, Coin.at]
      split <;> rfl

theorem asksS_congr {A A' : ℕ → Hash.Msg} (h : ∀ j, coinOf (A j) = coinOf (A' j)) : asksS A = asksS A' := by
  unfold asksS
  simp only [h]

/-- **The honest session reads the same coins at Core's answers and at the deployed coins.** -/
theorem asks_live (hfit : CountsFit s) (ω : Live s) :
    asksS (liveAnswers s ω) = asksS fun j => (Claims.coinSeq (coinsR s ω) j).bytes :=
  asksS_congr fun j => funext fun e => by
    rw [FlockComplete.JsonRT.coinOf_bytes, coinsR_at hfit]
    rfl

/-! ## The plan's positions -/

/-- The tail's length, and level 0's pair at its rounds `k₀ + 2` and `k₀ + 3`. -/
def tailAt (wide : Bool) (m : ℕ) : Bool :=
  match _root_.Flock.Zk.schedule wide m with
  | .ok (sch, _) => decide ((tailCoins sch).size = sch.k0 + 7 + 11 * (sch.levels.size - 1) + 4 ∧
      (tailCoins sch).getD (sch.k0 + 2) 0 = 2 ∧ (tailCoins sch).getD (sch.k0 + 3) 0 = 2)
  | .error _ => true

set_option maxRecDepth 100000 in
theorem tailAt_all (wide : Bool) : ∀ m, 25 ≤ m → m ≤ 35 → tailAt wide m = true := by
  intro m h1 h2
  cases wide <;> interval_cases m <;> decide +kernel

theorem tail_at {wide : Bool} {m : ℕ} {sch : _root_.Flock.Schedule} {tPad : ℕ}
    (hs : _root_.Flock.Zk.schedule wide m = .ok (sch, tPad)) :
    (tailCoins sch).size = sch.k0 + 7 + 11 * (sch.levels.size - 1) + 4 ∧
      (tailCoins sch).getD (sch.k0 + 2) 0 = 2 ∧ (tailCoins sch).getD (sch.k0 + 3) 0 = 2 := by
  obtain ⟨h1, h2⟩ := FlockSoundness.Discharge.ZkHidden.schedule_range hs
  simpa only [tailAt, hs, decide_eq_true_eq] using tailAt_all wide m h1 h2

section Good

variable {sch : _root_.Flock.Schedule} {tPad : ℕ} (hs : _root_.Flock.Zk.schedule t.wideLeaf t.m = .ok (sch, tPad))
  (hk6 : 6 ≤ t.c.kLog) {e : Array _root_.Flock.Claim}
  (hplan : s.schedule.plan = planZk t sch (2 + e.size)) (he : e.size = s.spec.points * t.regions.size)
include hs hk6 hplan

/-- The plan's length is a masked repetition's rounds. -/
theorem plan_length : s.schedule.plan.length = repRoundsT t (sch, tPad) e := by
  obtain ⟨h1, h2⟩ := FlockSoundness.Discharge.ZkHidden.schedule_range hs
  rw [hplan]
  simp only [planZk, replayCoins_toList, List.length_append, List.length_cons, List.length_replicate, List.length_nil,
    Array.length_toList, (tail_at hs).1, repRoundsT]
  omega

/-- Round `piopT + x` of a repetition draws the tail's `x`-th count. -/
theorem countAt_tail {q : ℕ} (hq : q < 2) {x : ℕ} (hx : x < (tailCoins sch).size) :
    countAt s (repAt s q + (piopT t e + x)) = (tailCoins sch).getD x 0 := by
  obtain ⟨h1, h2⟩ := FlockSoundness.Discharge.ZkHidden.schedule_range hs
  have hl : ((_root_.Flock.ZkServer.Session.replayCoins t.m t.c.kLog).toList ++
      (List.replicate (2 + e.size) 7 ++ [2 + e.size])).length = piopT t e := by
    simp only [replayCoins_toList, List.length_append, List.length_cons, List.length_replicate, List.length_nil, piopT]
    omega
  have hp : planZk t sch (2 + e.size) = ((_root_.Flock.ZkServer.Session.replayCoins t.m t.c.kLog).toList ++
      (List.replicate (2 + e.size) 7 ++ [2 + e.size])) ++ (tailCoins sch).toList := by
    simp [planZk]
  rw [countAt_rep hq, hplan, hp, List.getD_append_right _ _ _ _ (by omega), hl, Nat.add_sub_cancel_left]
  · simp [List.getD_eq_getElem?_getD, Array.getD_eq_getD_getElem?]
  · rw [hplan, hp, List.length_append, hl, Array.length_toList]
    omega

include he in
/-- **Outside `RefusedZk` a repetition's coins are good.** -/
theorem coinsT_live (hG : CountsFit s ∧ RankReads s t) {ω : Live s} (hω : ¬ RefusedZk s t ω) {q : ℕ} (hq : q < 2) :
    CoinsT t (sch, tPad) e (coinsR s ω) (repAt s q) := by
  obtain ⟨hfit, -, -, -, hR⟩ := hG
  obtain ⟨h1, h2⟩ := FlockSoundness.Discharge.ZkHidden.schedule_range hs
  obtain ⟨hsz, ha, hb⟩ := tail_at hs
  have hlen : (answerCounts s).length = 1 + 2 * s.schedule.plan.length := by
    rw [answerCounts_eq]
    simp only [List.length_cons, List.length_append]
    omega
  have hpl := plan_length hs hk6 hplan
  have hpi : piopT t e = piopRoundsZk s.spec t := by simp only [piopT, piopRoundsZk, he]
  have hc : ∀ x, x < (tailCoins sch).size → countAt s (repAt s q + (piopT t e + x)) = (tailCoins sch).getD x 0 :=
    fun x hx => countAt_tail hs hk6 hplan hq hx
  refine ⟨?_, fun j hj h => hω (.inl ⟨q, hq, j, hj, ?_, ?_⟩), fun h => hω (.inr (.inr (.inl ?_))), fun _ h =>
    hω (.inr (.inl ?_))⟩
  · rw [← hpl, hlen]
    unfold repAt
    interval_cases q <;> omega
  · exact lt_of_lt_of_le hj (hR q hq).1
  · rwa [coinsR_at hfit] at h
  · obtain ⟨-, hd⟩ := h
    have c0 := hc (sch.k0 + 2) (by omega)
    have c1 := hc (sch.k0 + 3) (by omega)
    rw [ha] at c0
    rw [hb] at c1
    dsimp only at hd
    simp only [coinsR_at hfit] at hd
    have e0 : repAt s q + piopT t e + (sch.k0 + 2) = repAt s q + (piopT t e + (sch.k0 + 2)) := by omega
    have e1 : repAt s q + (piopT t e + (sch.k0 + 2)) + 1 = repAt s q + (piopT t e + (sch.k0 + 3)) := by omega
    rw [e0, e1] at hd
    refine ⟨q, hq, piopT t e + (sch.k0 + 2), ?_, ?_, ?_, ?_, ?_⟩
    · unfold rhoOff; rw [hs, hpi]
    · rw [e1]; exact countAt_pos (by omega)
    · omega
    · rw [e1]; omega
    · rw [e1]; exact hd
  · rw [coinsR_at hfit] at h
    dsimp only at h
    have e0 : repAt s q + piopT t e + (sch.k0 + 7 + 11 * (sch.levels.size - 1)) + 2 =
        repAt s q + (piopT t e + (sch.k0 + 7 + 11 * (sch.levels.size - 1) + 2)) := by omega
    rw [e0] at h
    have hx : sch.k0 + 7 + 11 * (sch.levels.size - 1) + 2 < (tailCoins sch).size := by omega
    have c0 := hc _ hx
    have hpos : 0 < countAt s (repAt s q + (piopT t e + (sch.k0 + 7 + 11 * (sch.levels.size - 1) + 2))) := by
      rw [c0, Array.getD_eq_getD_getElem?, Array.getElem?_eq_getElem hx]
      exact ((tail_ok hs).1 _ (Array.getElem_mem hx)).1
    refine ⟨q, hq, piopT t e + (sch.k0 + 7 + 11 * (sch.levels.size - 1) + 2), ?_, countAt_pos hpos, hpos, h⟩
    unfold betaOff
    rw [hs, hpi]
    simp only [Nat.add_assoc]

end Good

/-- **Outside `RefusedZk` both repetitions' rank checks pass**: repetition `1`'s after repetition `0`'s claim points, and
repetition `0`'s alone. -/
theorem maskRankT_live (hfit : CountsFit s) {ω : Live s} (hω : ¬ RefusedZk s t ω) :
    MaskRankT t (coinsR s ω) (repAt s 1) (MaskRank.claimsAt t (coinsR s ω) (repAt s 0)) ∧
      MaskRankT t (coinsR s ω) (repAt s 0) #[] := by
  have h : MaskRankT t (coinsR s ω) (repAt s 1) (MaskRank.claimsAt t (coinsR s ω) (repAt s 0)) := by
    by_contra hb
    refine hω (.inr (.inr (.inr ?_)))
    unfold MaskRankT MaskRank.claimsAt at hb
    simp only [coinsR_at hfit, Bool.not_eq_true] at hb
    exact hb
  refine ⟨h, ?_⟩
  unfold MaskRankT at h ⊢
  rw [Array.empty_append]
  exact MaskRank.maskRankOk_append_left h

end FlockArgument.Masked
