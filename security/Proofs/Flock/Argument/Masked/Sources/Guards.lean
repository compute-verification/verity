import Proofs.Flock.Argument.Masked.Point
import Proofs.Flock.Argument.Masked.LiveCoins

/-!
# The model's checks at Core's coins

The table model (`tabZk z.table t` at `czZk`) guards each repetition's messages by three checks (`Session.guard`: the
rank check, `W^r` bijective, `β ≠ 0`), and the honest session by the same checks read off Core's coins (`ThrownZ`).
`passesZ_of`: where Core's coins show no refusal before round `n` (`RefBeforeZ`), every check whose round is before `n`
passes in the model, and so does every check before it in the session's order (`Session.passes`). The deployed
`famPasses_of` (`Claims/ZK/SentE.lean`) at our table.

* `guardSlotZ`: the round by which a check is seen: the rank check's, the round after the pair's second coin, the round
  after `β`'s. `slotsZ`: in a repetition they come in that order, and repetition `0`'s come before repetition `1`'s.
-/

set_option autoImplicit false

namespace FlockArgument.Masked

open Verity Verity.Flock Verity.Flock.Argument FlockArgument FlockDeploy
open FlockSoundness FlockSoundness.Discharge FlockSoundness.Discharge.Composed FlockSoundness.Discharge.ZkEveryCoin
open FlockSoundness.Refine FlockSoundness.Model FlockSoundness.Discharge.ZkSession FlockSoundness.ZK
open Rounds (Message History)

set_option synthInstance.maxSize 100000
set_option synthInstance.maxHeartbeats 1000000 -- instance search over the view's and the randomness's product types

variable {s : Setting} {t : _root_.Flock.Stmt}

/-- **The round by which repetition `r`'s phase-`p` check is seen**: its rank check's round, the round after its pair's
second coin, the round after its `β`'s. -/
def guardSlotZ (s : Setting) (t : _root_.Flock.Stmt) (r : ℕ) : Session.Phase → ℕ
  | .opening => rankSlotZ s t r
  | .restart => repAt s r + (rhoOff s t).getD 0 + 2
  | .inner => repAt s r + (betaOff s t).getD 0 + 1

/-- **The slots in order**: in a repetition, its rank check after `14` rounds, its pair after the rank check, `β` after
the pair; and repetition `0`'s `β` before repetition `1` starts. -/
theorem slotsZ (hc : CtxZ s t) (z : ZkHidden.ZkTab t) (r : ℕ) :
    repAt s r + 14 ≤ rankSlotZ s t r ∧ rankSlotZ s t r + 3 ≤ repAt s r + (rhoOff s t).getD 0 ∧
      (rhoOff s t).getD 0 + 2 ≤ (betaOff s t).getD 0 ∧ repAt s 0 + (betaOff s t).getD 0 + 2 ≤ repAt s 1 := by
  obtain ⟨p, sample, h, -, -, hs⟩ := hc
  have hset : ∃ b, Verity.Flock.Masked.setting p sample b = .ok s := by
    unfold Verity.Flock.Masked.fitted fittedWith at h
    obtain ⟨⟨spec, t⟩, -, h⟩ := FlockSoundness.except_bind_ok h
    dsimp only at h
    split at h
    case isFalse => cases h
    exact ⟨_, h⟩
  obtain ⟨b, hset⟩ := hset
  obtain ⟨sch, tPad, hz, -, -, hplan, -⟩ := plan_of_setting hset hs
  obtain ⟨h25, h35⟩ := FlockSoundness.Discharge.ZkHidden.schedule_range hz
  have hk6 : 6 ≤ t.c.kLog := z.wf.1.hk6
  have hpl := plan_length (e := Array.replicate (s.spec.points * t.regions.size) (default : _root_.Flock.Claim)) hz hk6
    (by rw [hplan, Array.size_replicate])
  simp only [FlockComplete.ZkTables.repRoundsT, Array.size_replicate] at hpl
  have hrho : (rhoOff s t).getD 0 = FlockComplete.piopRoundsZk s.spec t + (sch.k0 + 2) := by
    unfold rhoOff; rw [hz]; rfl
  have hbeta : (betaOff s t).getD 0 =
      FlockComplete.piopRoundsZk s.spec t + (sch.k0 + 7 + 11 * (sch.levels.size - 1)) + 2 := by
    unfold betaOff; rw [hz]; rfl
  have hr1 : repAt s 1 = repAt s 0 + s.schedule.plan.length := by unfold repAt; omega
  unfold rankSlotZ
  rw [hrho, hbeta, hr1, hpl]
  unfold FlockComplete.piopRoundsZk
  omega

/-- **The slots follow the session's order**: a check at an earlier position (`Session.pos`) is seen by an earlier
round. -/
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

/-- **The model's claim points are Core's**: claim `k`'s point at `czZk` is the `k`-th of both repetitions' claim
points at Core's coins (`pointsOf_reads`). -/
theorem pointsOf_czZk (z : ZkHidden.ZkTab t) (c : Message × Live s) (k : Fin _root_.Flock.Zk.RANK_POINTS) :
    Composed.pointsOf ((czZk s t z.table c).rest : Composed.RestOf z.table t) k =
      (ptsZ s t c.2 0 ++ ptsZ s t c.2 1)[k.val]! :=
  Claims.ZKMal.Masked.pointsOf_reads _ (fun r n e => liveCoin s c.2 (repAt s r + n) e) (fun _ => rfl) (fun _ => rfl)
    (fun _ => rfl) k

/-- **A check whose round is seen passes**: where Core's coins show no refusal before round `n`, the model's check of
repetition `r`'s phase `p` passes once its slot is before `n` (a failing rank check, a dependent pair or a zero `β`
would be a throw, `ThrownZ`). -/
theorem guardZ_of (hc : CtxZ s t) (z : ZkHidden.ZkTab t) (c : Message × Live s) {n : ℕ}
    (hn : ¬ RefBeforeZ s t c.2 n) (r : Fin 2) (p : Session.Phase) (h : guardSlotZ s t r.val p ≤ n) :
    Session.guard (fun _ : Fin 1 => (tabCZ s t z c).tab) (fun _ => (tabCZ s t z c).rep) 0 r p := by
  obtain ⟨a0, a1, a2, a3⟩ := slotsZ hc z r.val
  obtain ⟨sch, tPad⟩ : ∃ v, _root_.Flock.Zk.schedule t.wideLeaf t.m = .ok v := ⟨_, z.hz⟩
  cases p with
  | opening =>
    simp only [guardSlotZ] at h
    have hr0 : rankSlotZ s t 0 ≤ n := by
      have : repAt s 0 ≤ repAt s r.val := by unfold repAt; simp only [Nat.zero_mul, Nat.add_zero]; omega
      unfold rankSlotZ at h ⊢
      omega
    have hok : FlockComplete.MaskRank.maskRankOk ((if r.val = 1 then ptsZ s t c.2 0 else #[]) ++ ptsZ s t c.2 r.val)
        (Composed.maskWordsOf t) = true := by
      by_contra hb
      exact hn (.inr ⟨r.val, r.isLt, .inl ⟨hr0, h, Bool.eq_false_iff.2 hb⟩⟩)
    rcases Nat.lt_or_ge r.val 1 with hr | hr
    · have hr' : r = 0 := Fin.ext (by omega)
      subst hr'
      simp only [Fin.val_zero, zero_ne_one, ↓reduceIte, Array.empty_append] at hok
      refine Claims.ZKMal.Masked.rankOn_of _ (k := 2) (fun i => Composed.pointsOf ((czZk s t z.table c).rest :
          Composed.RestOf z.table t) ⟨i.val, lt_of_lt_of_le i.isLt (by decide)⟩)
        (tabZk z.table t).maskWords (fun a => ⟨a.1.val, ?_⟩)
        (fun a b hab => Subtype.ext (Fin.ext (by have e := Fin.ext_iff.1 hab; exact e))) (fun _ _ => rfl)
        (Claims.ZKMal.Masked.maskRankOk_compose rfl (fun i => ?_) hok)
      · have h2 : (if a.1.val < 2 then (0 : Fin 2) else 1) ≤ 0 := a.2
        by_contra hk
        rw [ite_eq_right hk] at h2
        exact absurd h2 (by decide)
      · rw [pointsOf_czZk, getElem!_def, getElem!_def,
          Array.getElem?_append_left (lt_of_lt_of_eq i.isLt rfl)]
    · have hr' : r = 1 := Fin.ext (by omega)
      subst hr'
      simp only [Fin.val_one, ↓reduceIte] at hok
      exact Claims.ZKMal.Masked.rankOn_of _ ((tabZk z.table t).points (czZk s t z.table c))
        (tabZk z.table t).maskWords (fun a => a.1) (fun a b hab => Subtype.ext hab) (fun _ _ => rfl)
        (Claims.ZKMal.Masked.maskRankOk_compose rfl (pointsOf_czZk z c) hok)
  | restart =>
    have hρ : _root_.Flock.Zk.rhoIndependent (coreK s c.2 (repAt s r.val + (rhoOff s t).getD 0),
        coreK s c.2 (repAt s r.val + (rhoOff s t).getD 0 + 1)) = true := by
      by_contra hb
      simp only [guardSlotZ] at h
      exact hn (.inr ⟨r.val, r.isLt, .inr (.inl ⟨(rhoOff s t).getD 0,
        by rw [rhoOff_eq (s := s) z.hz]; rfl, by omega, Bool.eq_false_iff.2 hb⟩)⟩)
    have he : ∀ a : _root_.Flock.F128, (tabCZ s t z c).embed (FlockSoundness.Refine.fOf a) =
        FlockLevel3.GF256.of ⟨a, 0⟩ := fun _ => rfl
    exact Composed.wr_bijective (tabCZ s t z c) r _ rfl rfl he hρ
  | inner =>
    have hb : (liveCoin s c.2 (repAt s r.val + (betaOff s t).getD 0) 0).isZero = false := by
      by_contra hb
      simp only [guardSlotZ] at h
      exact hn (.inr ⟨r.val, r.isLt, .inr (.inr ⟨(betaOff s t).getD 0,
        by rw [betaOff_eq (s := s) z.hz]; rfl, by omega, Bool.eq_true_of_not_eq_false hb⟩)⟩)
    exact Composed.fOf_ne_zero hb

/-- **Every check up to a seen slot passes** (`Session.passes`): the earlier checks' slots are earlier
(`guardSlotZ_mono`). The deployed `famPasses_of` at our table. -/
theorem passesZ_of (hc : CtxZ s t) (z : ZkHidden.ZkTab t) (c : Message × Live s) {n : ℕ}
    (hn : ¬ RefBeforeZ s t c.2 n) (r : Fin 2) (p : Session.Phase) (h : guardSlotZ s t r.val p ≤ n) :
    Session.passes (fun _ : Fin 1 => (tabCZ s t z c).tab) (fun _ => (tabCZ s t z c).rep) 0 r p := by
  intro j' r' p' hpos
  obtain rfl : j' = 0 := Subsingleton.elim _ _
  exact guardZ_of hc z c hn r' p' (le_trans (guardSlotZ_mono hc z hpos) h)

end FlockArgument.Masked
