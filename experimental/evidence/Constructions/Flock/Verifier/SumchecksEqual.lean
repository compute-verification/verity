import evidence.Constructions.Flock.Verifier.Sumchecks

/-! The shared sumchecks are each deployed text: in the clear plain Flock's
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
  simp only [bind_assoc,pure_bind,map_eq_pure_bind]
  refine bind_congr fun _ => bind_congr fun _ => bind_congr fun _ => bind_congr fun _ => bind_congr fun _ =>
    bind_congr fun outer => bind_congr fun _ => bind_congr fun _ => bind_congr fun z => ?_
  simp only [lift_refuse,lift_fold,plainReducing,bind_assoc,pure_bind]
  refine bind_congr fun _ => ?_
  rw [forIn_steps _ _ _ ((zerocheckRounds clear).round (pinned ++ outer) p) (fun i s => by
    simp only [Sumcheck.round,zerocheckRounds,challenge,bind_assoc,pure_bind,map_eq_pure_bind,
      comm (p.zerocheck.rounds[i]!).1 (pinned ++ outer)[i]!,← assoc (p.zerocheck.rounds[i]!).2])]
  refine bind_congr fun first => bind_congr fun _ => bind_congr fun _ => bind_congr fun _ => bind_congr fun _ =>
    bind_congr fun alpha => bind_congr fun beta => ?_
  simp only [lincheckClaim,comm p.zerocheck.finalA alpha]
  rw [forIn_steps _ _ _ ((lincheckRounds clear).round (pinned ++ outer) p) (fun i s => by
    simp only [Sumcheck.round,lincheckRounds,challenge,bind_assoc,pure_bind,map_eq_pure_bind,
      ← assoc (p.lincheck.rounds[i]!).2])]
  refine bind_congr fun second => ?_
  cases st.fold.folded alpha beta (skipWeights z) (first.2.extract 0 (st.fold.kLog - 6)) second.2 with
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
  simp only [bind_assoc,pure_bind,map_eq_pure_bind]
  refine bind_congr fun _ => bind_congr fun _ => bind_congr fun _ => bind_congr fun _ => bind_congr fun _ =>
    bind_congr fun _ => bind_congr fun _ => bind_congr fun outer => bind_congr fun _ => bind_congr fun _ =>
    bind_congr fun z => ?_
  simp only [liftM_pure,lift_fold,maskedReducing,bind_assoc,pure_bind]
  rw [forIn_steps _ _ _ ((zerocheckRounds (behind lay)).round (pinned ++ outer) p) (fun i s => by
    simp only [Sumcheck.round,zerocheckRounds,challenge,bind_assoc,pure_bind,map_eq_pure_bind,Slot.pad])]
  refine bind_congr fun first => bind_congr fun _ => bind_congr fun _ => bind_congr fun _ =>
    bind_congr fun alpha => bind_congr fun beta => ?_
  rw [forIn_steps _ _ _ ((lincheckRounds (behind lay)).round (pinned ++ outer) p) (fun i s => by
    simp only [Sumcheck.round,lincheckRounds,challenge,bind_assoc,pure_bind,map_eq_pure_bind,Slot.pad])]
  refine bind_congr fun second => ?_
  cases st.fold.folded alpha beta (skipWeights z) (first.2.extract 0 (st.kLog - 6)) second.2 with
  | error e => rfl
  | ok comb =>
    simp only [pure_bind]
    rfl

end Verity.Flock.Argument.Verifier
