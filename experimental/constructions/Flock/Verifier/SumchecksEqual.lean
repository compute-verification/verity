import constructions.Flock.Verifier.Sumchecks

/-! The shared sumchecks are each deployed text: in the clear, Flock's
    zerocheck and lincheck, given the two laws their products are reordered
    by, and behind the pads masked Flock's replay. -/
set_option autoImplicit false
namespace Verity.Flock.Argument.Verifier
open _root_.Flock
open _root_.Flock.Transcript
open _root_.Flock.Zk (Lin PadLayout Replayed)
open Verity.Local

/-- The deployed results, which carry the proof's final values beside the coins. -/
def Reduced.plain (p : _root_.Flock.Proof) (r : Reduced F128) : ZcOut × LcOut :=
  ({ z := r.zerocheck.z, rho := r.zerocheck.rounds, rRest := r.zerocheck.coordinates, vA := p.zerocheck.finalA,
     vB := p.zerocheck.finalB, vC := r.c },
    { w := r.w, rPrime := r.lincheck.skip, rIn := r.lincheck.rounds })

def plainReducing (st : Setup) : Reducing := { m := st.m, kLog := st.fold.kLog, digest := st.digest, fold := st.fold }

theorem plain_sumchecks (comm : Comm) (assoc : Assoc) (st : Setup) (p : _root_.Flock.Proof) :
    (do let zc ← bindAndZerocheck st.m st.digest (p.cap.foldl (· ++ ·) ByteArray.empty) p.zerocheck
        let lc ← lincheck st.fold zc p.lincheck
        return (zc,lc)) =
      Reduced.plain p <$> sumchecks clear (plainReducing st) none p := by
  unfold bindAndZerocheck lincheck sumchecks bindStatement outerPoint firstCoin lincheckCoins foldedCircuit lastCoin
  simp only [bind_assoc,pure_bind,map_eq_pure_bind,lift_refuse,lift_fold,plainReducing,lincheckClaim]
  repeat' same_step
  refine bind_congr fun _ => ?_
  refine bind_both (forIn_steps _ _ _ _ fun i s => by
    simp only [Sumcheck.round,zerocheckRounds,nextZerocheckClaim,heldMessage,challenge,bind_assoc,pure_bind,map_eq_pure_bind,
      comm (p.zerocheck.rounds[i]!).1 _,← assoc (p.zerocheck.rounds[i]!).2]) fun first => bind_congr fun _ => ?_
  repeat' same_step
  rw [comm p.zerocheck.finalA]
  refine bind_both (forIn_steps _ _ _ _ fun i s => by
    simp only [Sumcheck.round,lincheckRounds,nextLincheckClaim,heldMessage,challenge,bind_assoc,pure_bind,map_eq_pure_bind,
      ← assoc (p.lincheck.rounds[i]!).2]) fun second => ?_
  cases st.fold.folded _ _ _ (first.2.extract 0 (st.fold.kLog - 6)) second.2 with
  | error e => rfl
  | ok comb =>
    simp only [bind_assoc,pure_bind,element_beq_comm second.1]
    exact bind_congr fun _ => absorb_check ..

/-- The same, inside a run that continues from the lincheck's transcript. -/
theorem plain_sumchecks_run {α : Type} (comm : Comm) (assoc : Assoc) (st : Setup) (p : _root_.Flock.Proof) (t : Transcript)
    (next : ZcOut × Transcript → LcOut × Transcript → V α)
    (last : ∀ zc t t' lc, next (zc,t) lc = next (zc,t') lc) :
    ((bindAndZerocheck st.m st.digest (p.cap.foldl (· ++ ·) ByteArray.empty) p.zerocheck).run t >>= fun zc =>
        (lincheck st.fold zc.1 p.lincheck).run zc.2 >>= fun lc => next zc lc) =
      (sumchecks clear (plainReducing st) none p).run t >>= fun r =>
        next ((r.1.plain p).1,r.2) ((r.1.plain p).2,r.2) := by
  have h := congrArg (fun q => StateT.run q t >>= fun r => next (r.1.1,r.2) (r.1.2,r.2)) (plain_sumchecks comm assoc st p)
  simp only [StateT.run_bind,StateT.run_pure,map_eq_pure_bind,bind_assoc,pure_bind] at h
  rw [← h]
  exact bind_congr fun zc => bind_congr fun lc => last ..

def maskedReducing (st : Setup) : Reducing := { m := st.m, kLog := st.kLog, digest := st.digest, fold := st.fold }

/-- The two claims of the sumchecks, their values unused. -/
def Reduced.replayed (m kLog : Nat) (r : Reduced Lin) : Replayed :=
  { claims := abcClaims m kLog { z := r.zerocheck.z, rho := r.zerocheck.rounds, rRest := r.zerocheck.coordinates, vA := 0, vB := 0, vC := 0 }
      { w := 0, rPrime := r.lincheck.skip, rIn := r.lincheck.rounds },
    abValue := r.w, cValue := r.c, cons := r.constraints }

theorem masked_sumchecks (st : Setup) (lay : PadLayout) (p : _root_.Flock.Proof) (root : ByteArray) :
    _root_.Flock.Zk.replay st lay p root =
      Reduced.replayed st.m st.kLog <$> sumchecks (behind lay) (maskedReducing st) (some root) p := by
  unfold _root_.Flock.Zk.replay sumchecks bindStatement outerPoint firstCoin lincheckCoins foldedCircuit lastCoin
  simp only [bind_assoc,pure_bind,map_eq_pure_bind,liftM_pure,lift_fold,maskedReducing]
  repeat' same_step
  refine bind_both (forIn_steps _ _ _ _ fun i s => by
    simp only [Sumcheck.round,zerocheckRounds,nextZerocheckClaim,heldMessage,challenge,bind_assoc,pure_bind,map_eq_pure_bind,Slot.pad]) fun first => ?_
  repeat' same_step
  refine bind_both (forIn_steps _ _ _ _ fun i s => by
    simp only [Sumcheck.round,lincheckRounds,nextLincheckClaim,heldMessage,challenge,bind_assoc,pure_bind,map_eq_pure_bind,Slot.pad]) fun second => ?_
  cases st.fold.folded _ _ _ (first.2.extract 0 (st.kLog - 6)) second.2 with
  | error e => rfl
  | ok comb => simp only [pure_bind]; rfl

end Verity.Flock.Argument.Verifier
