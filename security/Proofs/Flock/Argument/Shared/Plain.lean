import Proofs.Flock.Argument.Shared.Reduce
import evidence.Constructions.Flock.Verifier.PlainSumchecks
import Proofs.Flock.Soundness.Discharge.Composed.Inner.ZerocheckReplay
import Proofs.Flock.Soundness.Refine.Arith

/-!
# Plain Flock's accepted zerocheck, from the shared reduce stage

`plain_zerocheck`: where the deployed `bindAndZerocheck; lincheck` returns from `t`, the zerocheck's coins are the
transcript's (`zAt`, `rOuterAt`, `rhoAt`, as the masked replay names them), the transcript is
`6 + (m − 6) + (k_log − 6)` rounds on, and the two zerocheck equations hold at those coins: `P_c(z) = final_c` and
`Zerocheck.claim … = final_a · final_b`, the clear checks `replay_rows_zero` reads (`hC`, `hF`). Proved by
`plain_sumchecks` and `sumchecks_ok` at `clear`; `Zerocheck.claim` writes two products in the other order, so this is
where F128's multiplication is used commutative and associative.
-/

set_option autoImplicit false

namespace FlockArgument.Shared

open Flock Transcript FlockSoundness.Refine
open Verity.Flock.Argument.Verifier
open FlockSoundness.Discharge.Composed
open FlockSoundness.Discharge.Composed.ZerocheckMasked (zAt rOuterAt rhoAt)

theorem f128_mul_comm (a b : F128) : a * b = b * a := by
  apply fOf_injective; simp only [fOf_mul]; ring

theorem f128_mul_assoc (a b c : F128) : a * b * c = a * (b * c) := by
  apply fOf_injective; simp only [fOf_mul]; ring

/-- In the clear the zerocheck's rounds are `Zerocheck.claim`. -/
theorem zerocheckAt_clear (m : ℕ) (p : Proof) (t : Transcript) :
    (zerocheckAt clear m p t).1 =
      Zerocheck.claim p.zerocheck (pinned ++ rOuterAt t) (rhoAt t (m - 6)) (zAt t) (m - 6) := by
  have hR : ∀ i < m - 6, (rhoAt t (m - 6))[i]! = (t.rounds[t.k + 3 + i]!).coins.getD 0 0 :=
    fun i hi => by rw [getElem!_pos _ i (by simp [rhoAt]; omega)]; simp [rhoAt]
  suffices ∀ n ≤ m - 6, (foldRounds (zerocheckRounds clear) (coordinatesAt t) p
      (fun i => (t.rounds[t.k + 3 + i]!).coins.getD 0 0) n (zerocheckClaim clear p (coin t 2))).1 =
      Zerocheck.claim p.zerocheck (pinned ++ rOuterAt t) (rhoAt t (m - 6)) (zAt t) n from this _ le_rfl
  intro n
  induction n with
  | zero => intro _; rfl
  | succ n ih =>
    intro hn
    rw [foldRounds, List.range'_concat, List.foldl_append, ← foldRounds, List.foldl_cons, List.foldl_nil]
    simp only [Nat.zero_add, Nat.one_mul]
    rw [ih (by omega), Zerocheck.claim, hR n (by omega)]
    dsimp only [zerocheckRounds, clear, Zerocheck.step, coordinatesAt, rOuterAt]
    rw [f128_mul_comm (pinned ++ (t.rounds[t.k + 1]!).coins)[n]!, f128_mul_assoc (p.zerocheck.rounds[n]!).2]

/-- **Plain Flock's accepted zerocheck at the transcript's coins.** -/
theorem plain_zerocheck (st : Setup) (p : Proof) (hm : 14 ≤ st.m) {t t' : Transcript} {zc : ZcOut} {lc : LcOut}
    (h : (do let zc ← bindAndZerocheck st.m st.digest (p.cap.foldl (· ++ ·) ByteArray.empty) p.zerocheck
             let lc ← lincheck st.fold zc p.lincheck
             return (zc, lc) : TM (ZcOut × LcOut)) t = .ok ((zc, lc), t')) :
    t'.rounds = t.rounds ∧ t'.k = t.k + 6 + (st.m - 6) + (st.fold.kLog - 6) ∧
      zc.z = zAt t ∧ zc.rRest = pinned ++ rOuterAt t ∧ zc.rho = rhoAt t (st.m - 6) ∧
      dot (lagrange nodesL den6Inv (zAt t)) p.zerocheck.round1c = p.zerocheck.finalC ∧
      Zerocheck.claim p.zerocheck (pinned ++ rOuterAt t) (rhoAt t (st.m - 6)) (zAt t) (st.m - 6) =
        p.zerocheck.finalA * p.zerocheck.finalB := by
  rw [plain_sumchecks] at h
  obtain ⟨r, hr, he⟩ := map_ok h
  obtain ⟨hr', hk', first, second, comb, third, h1, h2, -, -, rfl⟩ := sumchecks_ok clear _ _ p hm hr
  have e1 : valueC clear p (coin t 2) = finalC clear p := by
    cases hb : (valueC clear p (coin t 2) == finalC clear p) with
    | true => exact eq_of_beq hb
    | false => revert h1; simp only [clear, hb, Bool.false_eq_true, if_false]; intro h1; cases h1
  have e2 : (zerocheckAt clear st.m p t).1 = p.zerocheck.finalA * p.zerocheck.finalB := by
    have h2' : clear.tie .zerocheckFinal (zerocheckAt clear st.m p t).1
        (p.zerocheck.finalA * p.zerocheck.finalB) = .ok second := h2
    cases hb : ((zerocheckAt clear st.m p t).1 == p.zerocheck.finalA * p.zerocheck.finalB) with
    | true => exact eq_of_beq hb
    | false => revert h2'; simp only [clear, hb, Bool.false_eq_true, if_false]; intro h2'; cases h2'
  simp only [Reduced.plain, reduced, Prod.mk.injEq] at he
  obtain ⟨rfl, -⟩ := he
  exact ⟨hr', hk', rfl, rfl, foldRounds_snd .., e1, (zerocheckAt_clear st.m p t).symm.trans e2⟩

end FlockArgument.Shared
