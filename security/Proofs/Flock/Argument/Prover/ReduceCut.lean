import Proofs.Flock.Argument.Prover.Reduce
import Proofs.Flock.Claims.ZK.CutSession

/-!
# The cut prover's reduce stage is the same program

The simulator's cut prover (`FlockComplete.zerocheckCut`, `lincheckCut`) sends given masked values `mk` at their pad
indices and holds no trace. It is `reduce` at `cutOf lay mk`, a way of sending that ignores the value computed, on any
trace, but for the true values it does not compute: its `ZcOut` has `vA = vB = vC = 0` and its `LcOut` has `w = 0`.
-/

set_option autoImplicit false

namespace FlockArgument.Prover

open Flock Transcript
open Verity.Flock.Argument.Prover
open Verity.Flock.Argument.Verifier (Reducing)

variable {C : Type} (ch : Channel C)

/-- Send the given masked value at each slot's pad index, whatever was computed. -/
@[reducible] def cutOf (lay : Zk.PadLayout) (mk : Nat → F128) : Sends where
  one := fun s _ => mk (s.pad lay)
  row := fun s _ => (Array.range 64).map fun i => mk ((s i).pad lay)

/-- What the cut prover keeps of the zerocheck's results. -/
def cutOut (zc : ZcOut) : ZcOut := { zc with vA := 0, vB := 0, vC := 0 }

theorem zerocheckCut_eq (st : Reducing) (cap root : ByteArray) (lay : Zk.PadLayout) (mk : Nat → F128) (tr : Table) :
    FlockComplete.zerocheckCut (asksOf ch) st.m st.digest cap root lay mk =
      (fun r => (r.1, cutOut r.2)) <$> zerocheck ch (cutOf lay mk) st (some root) cap tr := by
  unfold FlockComplete.zerocheckCut zerocheck bindStatement outerPoint firstCoin finals
  simp only [sampleP_eq, map_eq_pure_bind, bind_assoc, pure_bind]
  refine bind_congr fun _ => bind_congr fun _ => bind_congr fun _ => bind_congr fun _ => bind_congr fun _ =>
    bind_congr fun _ => bind_congr fun _ => bind_congr fun x => bind_congr fun _ => bind_congr fun _ =>
    bind_congr fun z => ?_
  refine (forIn_follow_bind (fun s => (s.2.2,s.2.1)) _ (zerocheckTables st tr z,#[],#[]) _
    (Sumcheck.round ch (cutOf lay mk) (zerocheckRounds st.m) (pinned ++ x)) _ fun i s _ => ?_).trans ?_
  · simp only [Sumcheck.round, Verity.Flock.Argument.Prover.challenge, zerocheckRounds, map_eq_pure_bind, bind_assoc,
      pure_bind]
    rfl
  · rfl

theorem lincheckCut_eq (st : Reducing) (lay : Zk.PadLayout) (mk : Nat → F128) (tr : Table) (zc : ZcOut) :
    FlockComplete.lincheckCut (asksOf ch) st.fold st.m lay mk zc =
      (fun r => (r.1, { r.2 with w := 0 })) <$> Verity.Flock.Argument.Prover.lincheck ch (cutOf lay mk) st tr zc := by
  unfold FlockComplete.lincheckCut Verity.Flock.Argument.Prover.lincheck lincheckCoins lincheckTables lastCoin
  simp only [sampleP_eq, map_eq_pure_bind, bind_assoc, pure_bind]
  refine bind_congr fun _ => bind_congr fun alpha => bind_congr fun beta => ?_
  cases e : st.fold.fold alpha (skipWeights zc.z) (zc.rho.extract 0 (st.fold.kLog - 6)) with
  | error e => rfl
  | ok full =>
    refine (forIn_follow_bind (fun s => (s.2.2,s.2.1)) _ ((full.modify st.fold.pin (· + beta),
      (Array.range (2 ^ st.fold.kLog)).map fun col =>
        sumF (eqTable (zc.rho.extract (st.fold.kLog - 6) (st.m - 6))).size fun o =>
          if tr.z[col + 2 ^ st.fold.kLog * o]! then (eqTable (zc.rho.extract (st.fold.kLog - 6) (st.m - 6)))[o]! else 0),
      #[],#[]) _ (Sumcheck.round ch (cutOf lay mk) lincheckRounds zc.rRest) _ fun i s _ => ?_).trans ?_
    · simp only [Sumcheck.round, Verity.Flock.Argument.Prover.challenge, lincheckRounds, map_eq_pure_bind, bind_assoc,
        pure_bind]
      rfl
    · rfl

end FlockArgument.Prover
