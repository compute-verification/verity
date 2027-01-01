module

public import constructions.FlockTyped.OpeningProgram
public import Proofs.Constructions.FlockTyped.FrontProjection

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
      (Sum.elim (fun _ => Linear.verifier) (fun _ => Linear.prover)) (fun _ => Linear.prover)
      (inputs (S := Scalar) f (scalar r)) = [⟨Linear.verifier,Linear.prover,r⟩] := by
  let := (batch (f.size/2) Scalar Pair).order
  let := ((axis (f.size/2)).prod Column).order
  let := Scalar.order
  unfold receive
  erw [deliveryPlan_annotate (tag := Linear.prover) _ rfl,deliveries_self,List.append_nil]
  unfold inputs
  erw [deliveries_sum,deliveries_self]
  rfl

theorem send_plan (f : Front E) :
    (send (f.size/2)).deliveryPlan some eval (fun _ => false)
      (fun _ => Linear.prover) (fun _ => Linear.verifier) (inputs (S := Pair) f (coefficients (0,0))) =
      [⟨Linear.prover,Linear.verifier,f.message.1⟩,⟨Linear.prover,Linear.verifier,f.message.2⟩] := by
  let := (batch (f.size/2) Pair Column).order
  have h := send_eq f
  unfold send run at h
  rw [Verity.Circuit.Program.run_annotate] at h
  unfold send
  erw [deliveryPlan_annotate (tag := Linear.prover) _ rfl,deliveries_self,List.nil_append,h]
  rfl

theorem sample_projects (n : Nat) : Projectable some (evaluateAt n) :=
  Projectable.annotate _ rfl (congrArg (fun b => b && true) (equality_local n))

/-- The sample keeps its weights local, even for a constant table.
The point arrives in coordinate order before the value is returned. -/
theorem sample_plan {F : Type} [Zero F] [Add F] [Mul F] [OfNat F 1] (g : Nat → F) (z : List F) :
    (evaluateAt z.length).deliveryPlan some eval (fun _ => false)
      (Sum.elim (fun _ => Linear.verifier) (fun _ => Linear.prover))
      (Sum.elim (fun _ => Linear.verifier) (fun _ => Linear.prover)) (sampleInputs g z) =
      (z.map fun r => ⟨Linear.verifier,Linear.prover,r⟩) ++
        [⟨Linear.prover,Linear.verifier,(sample g z).2⟩] := by
  have h := evaluateAt_eq g z
  unfold evaluateAt run at h
  rw [Verity.Circuit.Program.run_annotate] at h
  unfold evaluateAt
  erw [deliveryPlan_annotate (tag := Linear.prover) _ rfl,h,deliveries_sum,deliveries_self,
    List.append_nil]
  have split := deliveries_bundles (fun _ : Scalar.Pos => Linear.prover)
    (fun _ : (Size z.length).Pos => Linear.prover) (fun _ => Linear.verifier) (fun _ => Linear.prover)
    (scalar (sample g z).2) (fun i => eqList z i.val)
  rw [Sum.elim_lam_const_lam_const,deliveries_self,List.append_nil] at split
  erw [split]
  erw [Verity.Circuit.Program.deliveries_axis (show Linear.verifier ≠ Linear.prover by decide) z.get]
  rw [show List.ofFn z.get = z by apply List.ext_getElem <;> simp]
  rfl

end Constructions.FlockTyped.Lanes
