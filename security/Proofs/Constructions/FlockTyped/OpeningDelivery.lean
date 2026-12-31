module

public import constructions.FlockTyped.OpeningProgram
public import security.Proofs.Structured

/-! In an opening a challenge travels once for the whole front, followed
by two extension elements. Apply Program.delivered_prefix to either plan
to stop just before any refused element. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Lanes
open Verity Verity.Dataflow Verity.Dataflow.Projection Endpoint Arithmetic Linear
open Verity.Circuit.Shape (batch axis prod)
open Verity.Circuit.Program (Projectable deliveryPlan deliveryPlan_annotate)

theorem receive_projects (h : Nat) : Projectable some (receive h) :=
  Projectable.annotate _ rfl rfl

theorem send_projects (h : Nat) : Projectable some (send h) :=
  Projectable.annotate _ rfl rfl

variable {E : Type} [Zero E] [Add E] [Mul E] [Extension E]

theorem receive_plan (f : Front E) (r : Wide E) :
    (receive (f.size/2)).deliveryPlan some eval (fun _ => false)
      (Sum.elim (fun _ => verifier) (fun _ => prover)) (fun _ => prover)
      (inputs (S := Scalar) f (scalar r)) = [⟨verifier,prover,r⟩] := by
  letI := (batch (f.size/2) Scalar Pair).order
  letI := ((axis (f.size/2)).prod Column).order
  letI := Scalar.order
  unfold receive
  erw [deliveryPlan_annotate (tag := prover) _ rfl,deliveries_self,List.append_nil]
  unfold inputs
  erw [deliveries_sum,deliveries_self]
  rfl

theorem send_plan (f : Front E) :
    (send (f.size/2)).deliveryPlan some eval (fun _ => false)
      (fun _ => prover) (fun _ => verifier) (inputs (S := Pair) f (coefficients (0,0))) =
      [⟨prover,verifier,f.message.1⟩,⟨prover,verifier,f.message.2⟩] := by
  letI := (batch (f.size/2) Pair Column).order
  have h := send_eq f
  unfold send run at h
  rw [Verity.Circuit.Program.run_annotate] at h
  unfold send
  erw [deliveryPlan_annotate (tag := prover) _ rfl,deliveries_self,List.nil_append,h]
  rfl

end Constructions.FlockTyped.Lanes
