import Proofs.Flock.Argument.Shared.Reduce
import evidence.Constructions.Flock.Verifier.MaskedSumchecks
import Proofs.Flock.Soundness.Discharge.Composed.Inner.ZerocheckReplay

/-!
# The masked replay's zerocheck rows, from the shared reduce stage

`replay_zerocheck`: the statement of `ZerocheckMasked.replay_zerocheck`, proved by `masked_sumchecks` and
`sumchecks_ok` at `behind lay`, where every tie emits its constraint, so no step of `Zk.replay` is walked here.
Soundness on the programs reads it: `masked_sumchecks_accepts` gives the other direction.
-/

set_option autoImplicit false

namespace FlockArgument.Shared

open Flock Transcript FlockSoundness.Refine
open Verity.Flock.Argument.Verifier
open FlockSoundness.Discharge.Composed.ZerocheckMasked
open Flock.Zk (Lin PadLayout Replayed)

/-- A run of `Zk.replay` is a run of the shared sumchecks behind the pads. -/
theorem replay_ok {st : Setup} {lay : PadLayout} {p : Proof} {root : ByteArray} {t t' : Transcript} {rp : Replayed}
    (h : Zk.replay st lay p root t = .ok (rp, t')) :
    ∃ r, sumchecks (behind lay) (maskedReducing st) (some root) p t = .ok (r, t') ∧
      rp = Reduced.replayed st.m st.kLog r := by
  rw [masked_sumchecks] at h
  exact map_ok h

theorem behind_tie {lay : PadLayout} {τ : Tie} {x y : Lin} {c : Array (String × Lin)}
    (h : (behind lay).tie τ x y = .ok c) : c = #[(τ.constraint, x.add y)] := by
  cases h; rfl

/-- Behind the pads the zerocheck's rounds are `running`. -/
theorem zerocheckAt_behind (lay : PadLayout) (m : ℕ) (p : Proof) (t : Transcript) :
    (zerocheckAt (behind lay) m p t).1 =
      running lay p.zerocheck (pinned ++ rOuterAt t) (rhoAt t (m - 6)) (zAt t) (m - 6) := by
  have hR : ∀ i < m - 6, (rhoAt t (m - 6))[i]! = (fun i => (t.rounds[t.k + 3 + i]!).coins.getD 0 0) i :=
    fun i hi => by rw [getElem!_pos _ i (by simp [rhoAt]; omega)]; simp [rhoAt]
  have e := fold_rounds lay p.zerocheck (pinned ++ rOuterAt t) (zAt t) _ (rhoAt t (m - 6)) (m - 6) hR _ le_rfl
  exact congrArg Prod.fst e

/-- **`ZerocheckMasked.replay_zerocheck`, from the shared reduce stage.** -/
theorem replay_zerocheck (st : Setup) (lay : PadLayout) (p : Proof) (root : ByteArray) {t t' : Transcript}
    {rp : Replayed} (hm : 14 ≤ st.m) (h : Zk.replay st lay p root t = .ok (rp, t')) :
    rp.cons[0]! = ("zerocheck c_eval", (computedC lay p.zerocheck (zAt t)).add (fcL lay p.zerocheck)) ∧
      rp.cons[1]! = ("zerocheck final a·b",
        (running lay p.zerocheck (pinned ++ rOuterAt t) (rhoAt t (st.m - 6)) (zAt t) (st.m - 6)).add
          (prodL lay p.zerocheck)) ∧
      rp.claims[1]! = { value := 0, skip := skipWeights (zAt t), x := pinned ++ rOuterAt t } ∧
      rp.cValue = fcL lay p.zerocheck := by
  obtain ⟨r, hr, rfl⟩ := replay_ok h
  obtain ⟨-, -, first, second, comb, third, h1, h2, -, h3, rfl⟩ := sumchecks_ok (behind lay) _ _ p hm hr
  rw [behind_tie h1, behind_tie h2, behind_tie h3]
  refine ⟨rfl, ?_, rfl, rfl⟩
  show (_, (zerocheckAt (behind lay) st.m p t).1.add _) = _
  rw [zerocheckAt_behind]
  rfl

end FlockArgument.Shared
