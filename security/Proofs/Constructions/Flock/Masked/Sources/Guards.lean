import Proofs.Constructions.Flock.Masked.Point
import Proofs.Constructions.Flock.Masked.LiveCoins
import Proofs.Flock.Claims.ZK.SentE

/-!
# The model's checks at Core's coins

The table model guards each repetition's messages by three checks: the mask rank, the pair `ρ`, `β ≠ 0`. `passesZ_of`:
where Core's coins show no refusal before round `n`, every check whose round is before `n` passes in the model.
-/

namespace FlockArgument.Masked

open Verity Verity.Flock Verity.Flock.Argument FlockArgument FlockDeploy
open FlockSoundness FlockSoundness.Discharge FlockSoundness.Discharge.Composed FlockSoundness.Discharge.ZkEveryCoin
open FlockSoundness.Refine FlockSoundness.Model FlockSoundness.Discharge.ZkSession FlockSoundness.ZK
open Rounds (Message History)

set_option synthInstance.maxSize 100000
set_option synthInstance.maxHeartbeats 1000000 -- instance search over the view's and the randomness's product types

variable {s : Setting} {t : _root_.Flock.Stmt}

/-- The round by which repetition `r`'s phase-`p` check is seen: its rank check's round, the round after its pair's
second coin, the round after its `β`'s. -/
def guardSlotZ (s : Setting) (t : _root_.Flock.Stmt) (r : ℕ) : Session.Phase → ℕ
  | .opening => rankSlotZ s t r
  | .restart => repAt s r + (rhoOff s t).getD 0 + 2
  | .inner => repAt s r + (betaOff s t).getD 0 + 1

/-- In a repetition the rank check is seen after `14` rounds, then the pair, then `β`; and repetition `0`'s `β` is seen
before repetition `1` starts. -/
theorem slotsZ (hc : CtxZ s t) (z : ZkHidden.ZkTab t) (r : ℕ) :
    repAt s r + 14 ≤ rankSlotZ s t r ∧ rankSlotZ s t r + 3 ≤ repAt s r + (rhoOff s t).getD 0 ∧
      (rhoOff s t).getD 0 + 2 ≤ (betaOff s t).getD 0 ∧ repAt s 0 + (betaOff s t).getD 0 + 2 ≤ repAt s 1 := by
  obtain ⟨p, sample, h, -, -, hs⟩ := hc
  obtain ⟨b, hset, -⟩ := settingWith_of_fitted Verity.Flock.Masked.ops h
  obtain ⟨sch, tPad, hz, -, -, hplan⟩ := plan_of_setting hset hs
  obtain ⟨h25, h35⟩ := FlockSoundness.Discharge.ZkHidden.schedule_range hz
  have hk6 : 6 ≤ t.c.kLog := z.wf.1.hk6
  have hpl := repRounds_eq hz hplan
  simp only [FlockDeploy.repRounds, hz, ↓reduceIte] at hpl
  have hrho : (rhoOff s t).getD 0 = FlockComplete.piopRoundsZk s.spec t + (sch.k0 + 2) := by
    unfold rhoOff; rw [hz]; rfl
  have hbeta : (betaOff s t).getD 0 =
      FlockComplete.piopRoundsZk s.spec t + (sch.k0 + 7 + 11 * (sch.levels.size - 1)) + 2 := by
    unfold betaOff; rw [hz]; rfl
  have hr1 : repAt s 1 = repAt s 0 + s.schedule.plan.length := by unfold repAt; omega
  unfold rankSlotZ
  rw [hrho, hbeta, hr1, ← hpl]
  unfold FlockComplete.piopRoundsZk
  omega

/-- A check at an earlier position in the session's order is seen by an earlier round. -/
theorem guardSlotZ_mono (hc : CtxZ s t) (z : ZkHidden.ZkTab t) {r r' : Fin 2} {p p' : Session.Phase}
    (h : Session.pos (0 : Fin 1) r' p' ≤ Session.pos (0 : Fin 1) r p) :
    guardSlotZ s t r'.val p' ≤ guardSlotZ s t r.val p := by
  obtain ⟨a0, a1, a2, a3⟩ := slotsZ hc z r.val
  obtain ⟨b0, b1, b2, -⟩ := slotsZ hc z r'.val
  have hr0 : repAt s 0 ≤ repAt s 1 := by unfold repAt; omega
  simp only [Session.pos, Fin.val_zero, Nat.mul_zero, Nat.zero_add] at h
  rcases r with ⟨_ | _ | _, hr⟩ <;> rcases r' with ⟨_ | _ | _, hr'⟩ <;>
    cases p <;> cases p' <;> simp only [Session.Phase.idx] at h <;>
    simp only [guardSlotZ, rankSlotZ, Nat.zero_add] at a0 a1 b0 b1 ⊢ <;> omega

/-- The model's table at Core's coins. -/
noncomputable abbrev tabCZ (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) (c : Message × Live s) :=
  (tabZk z.table t).T (czZk s t z.table c)

/-- The model's claim points are both repetitions' claim points at Core's coins. -/
theorem pointsOf_czZk (z : ZkHidden.ZkTab t) (c : Message × Live s) (k : Fin _root_.Flock.Zk.RANK_POINTS) :
    Composed.pointsOf ((czZk s t z.table c).rest : Composed.RestOf z.table t) k =
      (ptsZ s t c.2 0 ++ ptsZ s t c.2 1)[k.val]! :=
  Claims.ZKMal.Masked.pointsOf_reads _ (fun r n e => liveCoin s c.2 (repAt s r + n) e) (fun _ => rfl) (fun _ => rfl)
    (fun _ => rfl) k

/-- Where Core's coins show no refusal before round `n`, the model's check of repetition `r`'s phase `p` passes once its
slot is before `n`. -/
theorem guardZ_of (hc : CtxZ s t) (z : ZkHidden.ZkTab t) (c : Message × Live s) {n : ℕ}
    (hn : ¬ RefBeforeZ s t c.2 n) (r : Fin 2) (p : Session.Phase) (h : guardSlotZ s t r.val p ≤ n) :
    Session.guard (fun _ : Fin 1 => (tabCZ s t z c).tab) (fun _ => (tabCZ s t z c).rep) 0 r p := by
  obtain ⟨a0, a1, a2, a3⟩ := slotsZ hc z r.val
  refine Claims.ZKMal.Masked.tableGuard_any Claims.ZKMal.Masked.PE z.table (czZk s t z.table c)
    (fun r n e => liveCoin s c.2 (repAt s r + n) e) (fun _ => rfl) (fun _ => rfl) (fun _ => rfl) r p ?_ ?_ ?_ <;>
    rintro rfl <;> simp only [guardSlotZ] at h
  · have hr0 : rankSlotZ s t 0 ≤ n := by
      have : repAt s 0 ≤ repAt s r.val := by unfold repAt; simp only [Nat.zero_mul, Nat.add_zero]; omega
      unfold rankSlotZ at h ⊢
      omega
    by_contra hb
    exact hn (.inr ⟨r.val, r.isLt, .inl ⟨hr0, h, Bool.eq_false_iff.2 hb⟩⟩)
  · by_contra hb
    exact hn (.inr ⟨r.val, r.isLt, .inr (.inl ⟨(rhoOff s t).getD 0,
      by rw [rhoOff_eq (s := s) z.hz]; rfl, by omega, Bool.eq_false_iff.2 hb⟩)⟩)
  · by_contra hb
    exact hn (.inr ⟨r.val, r.isLt, .inr (.inr ⟨(betaOff s t).getD 0,
      by rw [betaOff_eq (s := s) z.hz]; rfl, by omega, Bool.eq_true_of_not_eq_false hb⟩)⟩)

/-- Every check up to a seen slot passes. -/
theorem passesZ_of (hc : CtxZ s t) (z : ZkHidden.ZkTab t) (c : Message × Live s) {n : ℕ}
    (hn : ¬ RefBeforeZ s t c.2 n) (r : Fin 2) (p : Session.Phase) (h : guardSlotZ s t r.val p ≤ n) :
    Session.passes (fun _ : Fin 1 => (tabCZ s t z c).tab) (fun _ => (tabCZ s t z c).rep) 0 r p := by
  intro j' r' p' hpos
  obtain rfl : j' = 0 := Subsingleton.elim _ _
  exact guardZ_of hc z c hn r' p' (le_trans (guardSlotZ_mono hc z hpos) h)

/-- Repetition `r`'s outer coins are not `1` where no refusal is seen before a round past its second. -/
theorem outer_ne_oneZ {ω : Live s} {n : ℕ} (hn : ¬ RefBeforeZ s t ω n) (r : Fin 2) (h : repAt s r.val + 1 < n) :
    ∀ k < t.m - 13, FlockComplete.coinOf (liveAnswers s ω (repAt s r.val + 1)) k ≠ 1 := by
  intro k hk h1
  by_cases hc : k < countAt s (repAt s r.val + 1)
  · exact hn (.inl ⟨r.val, r.isLt, h, k, hk, hc, h1⟩)
  · have h0 : liveCoin s ω (repAt s r.val + 1) k = 0 := liveCoin_past (by omega)
    have h1' : liveCoin s ω (repAt s r.val + 1) k = 1 := h1
    rw [h0] at h1'
    exact absurd h1' (by decide)

/-- Every check is seen within Core's rounds: each repetition's checks come before its last round. -/
theorem guardSlotZ_le (hc : CtxZ s t) (z : ZkHidden.ZkTab t) (r : Fin 2) (p : Session.Phase) :
    guardSlotZ s t r.val p ≤ (answerCounts s).length := by
  obtain ⟨a0, a1, a2, a3⟩ := slotsZ hc z r.val
  have hN : (answerCounts s).length = 1 + 2 * s.schedule.plan.length := by
    simp only [answerCounts, List.length_cons, List.length_map, rounds_length]
    omega
  have hr : repAt s r.val ≤ repAt s 0 + s.schedule.plan.length := by
    unfold repAt
    rcases r with ⟨_ | _ | _, hr⟩ <;> simp at hr ⊢
  have h1 : repAt s 1 = repAt s 0 + s.schedule.plan.length := by unfold repAt; omega
  have h0 : repAt s 0 = 1 := by unfold repAt; omega
  cases p <;> simp only [guardSlotZ, rankSlotZ] at a0 a1 ⊢ <;> omega

/-- With no refusal seen in the run, the model admits Core's coins. -/
theorem admitsZ_of (hc : CtxZ s t) (z : ZkHidden.ZkTab t) (c : Message × Live s)
    (hn : ¬ RefBeforeZ s t c.2 (answerCounts s).length) :
    (tabZk z.table t).Admits (czZk s t z.table c) := by
  have hS := fun r p => guardSlotZ_le hc z r p
  refine ⟨fun r => ?_, ?_, fun r => ?_, fun r x hx => ?_⟩
  · have h := hS r .inner
    simp only [guardSlotZ] at h
    by_contra hb
    exact hn (.inr ⟨r.val, r.isLt, .inr (.inr ⟨(betaOff s t).getD 0,
      by rw [betaOff_eq (s := s) z.hz]; rfl, by omega, Bool.eq_true_of_not_eq_false hb⟩)⟩)
  · have h := hS 1 .opening
    have h0 := hS 0 .opening
    simp only [guardSlotZ, Fin.val_one, Fin.val_zero] at h h0
    have hok : FlockComplete.MaskRank.maskRankOk (ptsZ s t c.2 0 ++ ptsZ s t c.2 1) (Composed.maskWordsOf t) = true := by
      by_contra hb
      exact hn (.inr ⟨1, by norm_num, .inl ⟨h0, h, by simpa using Bool.eq_false_iff.2 hb⟩⟩)
    exact Claims.ZKMal.Masked.maskRankOk_compose rfl (pointsOf_czZk z c) hok
  · have h := hS r .restart
    simp only [guardSlotZ] at h
    by_contra hb
    exact hn (.inr ⟨r.val, r.isLt, .inr (.inl ⟨(rhoOff s t).getD 0,
      by rw [rhoOff_eq (s := s) z.hz]; rfl, by omega, Bool.eq_false_iff.2 hb⟩)⟩)
  · have h := hS r .opening
    obtain ⟨a0, -, -, -⟩ := slotsZ hc z r.val
    simp only [guardSlotZ] at h
    obtain ⟨⟨i, hi⟩, rfl⟩ := List.mem_ofFn.1 hx
    rw [(czZk_reads s t z.table c r).2.2]
    exact outer_ne_oneZ hn r (by omega) i hi

end FlockArgument.Masked
