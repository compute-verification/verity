module

public import Proofs.Constructions.FlockTyped.FixedPlan
public import Proofs.Constructions.FlockTyped.DeployedFrontPlan

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Endpoint Rounds Network

theorem front_tests (S : Constraints) :
    (frontChecks S).tests = (frontLengths S).map fun n => Frame.checkWidth (n * 128) := by
  let row := Frame.checkWidth (128*128)
  let pair := Frame.checkWidth (2*128)
  change (row :: ((List.replicate (S.m-6) [pair]).flatten ++ [pair])) ++
    (((List.replicate (S.kLog-6) [pair]).flatten ++ [Frame.checkWidth (64*128)]) ++
    ((List.replicate S.claims [row]).flatten ++ [])) = _
  simp [frontLengths,pair,row]

open _root_.Flock (F128 phi8 den6Inv)

/-- No access to the witness is needed to produce this endpoint. Any
table gives the same result, and incoming bits come from the live peer.
The largest reply is a pair of 64-element rows or one 128-element slice. -/
theorem front_endpoint {A : Type} (S : Constraints) (z : Table S) (points : LinkPoints F128 S)
    (ch : RepetitionCoins F128 S) (ve : Evaluations F128 F128 S)
    (vc : Fin S.claims → Claim F128 F128 S) (limit : Nat) (fit : 128 * 128 ≤ limit)
    (k : Option Message → Endpoint Party Bool A) :
    let log := frontPlan S z (fun j => phi8 j.val) den6Inv circuitSkip pinned (Link.claims S points)
      ch ve vc (Linear.verifierRow S circuitLagrange)
    ((frontChecks S).endpoint limit (ch.zerocheck,ch.lincheck,ch.ringSwitch) >>= fun a =>
      k (a.map List.flatten)) =
    receivePlan (log.flatMap (Delivery.expand numberCodec.encode)) (fun ys => k (some ys)) := by
  refine FieldTrace.endpoint numberCodec 128 (by decide) deployed_codecs.long deployed_codecs.back
    (projected_front_trace S z points ch ve vc) (frontChecks S) (front_tests S) limit ?_ k
  intro n hn
  simp [frontLengths,List.mem_replicate] at hn
  omega

end Constructions.FlockTyped.Deployed
