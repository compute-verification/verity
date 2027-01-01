module

public import Proofs.Constructions.FlockTyped.FrontDelivery
public import Proofs.Constructions.FlockTyped.SkipProgram
public import Proofs.Constructions.FlockTyped.DeployedCodecs
public import constructions.FlockTyped.LinkProgram
public import constructions.FlockTyped.LincheckFold

/-! Compare the actual projected fields with the deployed bit transcript.
The verifier's intermediate claims may be arbitrary. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Network Linear
open _root_.Flock (F128 phi8 den6Inv)

theorem projected_front_trace (S : Constraints) (z : Table S) (points : LinkPoints F128 S)
    (ch : RepetitionCoins F128 S) (ve : Evaluations F128 F128 S)
    (vc : Fin S.claims → Claim F128 F128 S) :
    let log := frontPlan S z (fun j => phi8 j.val) den6Inv circuitSkip pinned (Link.claims S points)
      ch ve vc (verifierRow S circuitLagrange)
    let front := frontPhase numberCodec 128 S
    let response := (honestFront lagrange skip pinned packing S z (link S points) ch).2
    FieldTrace numberCodec 128 front response (ch.zerocheck,ch.lincheck,ch.ringSwitch)
      (frontLengths S) log := by
  have law : weights (fun j : Fin 64 => phi8 j.val) den6Inv 1 = lagrange := by
    rw [← circuitLagrange_eq]
    funext x
    rw [circuitLagrange,interpolateAt,Arithmetic.collect_eq,interpolate_eq,entry_ofFn]
    rfl
  have trace := frontPlan_trace S z (fun j => phi8 j.val) den6Inv circuitSkip pinned packing
    (Link.claims S points) ch ve vc (verifierRow S circuitLagrange) numberCodec 128 (by decide)
    deployed_codecs.long deployed_codecs.back
  dsimp only at trace ⊢
  rw [law,circuitSkip_eq,Link.claims_eq mul_zero mul_one add_zero] at trace
  rw [circuitSkip_eq,Link.claims_eq mul_zero mul_one add_zero]
  exact trace

theorem projected_front (S : Constraints) (z : Table S) (points : LinkPoints F128 S)
    (ch : RepetitionCoins F128 S) (ve : Evaluations F128 F128 S)
    (vc : Fin S.claims → Claim F128 F128 S) :
    let log := frontPlan S z (fun j => phi8 j.val) den6Inv circuitSkip pinned (Link.claims S points)
      ch ve vc (verifierRow S circuitLagrange)
    let front := frontPhase numberCodec 128 S
    let response := (honestFront lagrange skip pinned packing S z (link S points) ch).2
    log.flatMap (Endpoint.Delivery.expand numberCodec.encode) =
      packets Linear.prover Linear.verifier id id front.turns (front.messages response)
        (front.draws (ch.zerocheck,ch.lincheck,ch.ringSwitch)) := by
  exact FieldTrace.bitLog numberCodec 128 (by decide) deployed_codecs.long deployed_codecs.back
    (projected_front_trace S z points ch ve vc)

end Constructions.FlockTyped.Deployed
