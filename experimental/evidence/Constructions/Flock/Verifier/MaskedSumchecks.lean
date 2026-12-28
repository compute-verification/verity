import evidence.Constructions.Flock.Verifier.Sumchecks

/-! Behind the pads the same sumchecks are masked Flock's deployed replay. -/
set_option autoImplicit false
namespace Verity.Flock.Argument.Verifier
open _root_.Flock
open _root_.Flock.Transcript
open _root_.Flock.Zk (Lin PadLayout Replayed)
open Verity.Local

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
