module

public import constructions.FlockTyped.OpeningProgram
public import security.Proofs.Structured
public import Proofs.Constructions.FlockTyped.OpeningPhaseLaw
public import Proofs.Constructions.FlockTyped.PhaseDelivery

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

/-- A sample carries one base-field value followed by the two extension
elements from the projected prover. Their boundaries need no extra bits. -/
theorem sample_readStream (f : Front E) (y : E) (zcols : Nat)
    (c : Codec E) (bits : Nat) (width : ∀ x, (c.encode x).length = bits)
    (back : ∀ x, c.decode (c.encode x) = some x) (rest : Rounds.Message) :
    let log := (send (f.size/2)).deliveryPlan some eval (fun _ => false)
      (fun _ => Linear.prover) (fun _ => Linear.verifier) (inputs (S := Pair) f (coefficients (0,0)))
    let n := Format.number c bits
    let stream := c.encode y ++ log.flatMap (fun e => n.wide.write e.value)
    (samplePhase c bits zcols).readStream (stream ++ rest) =
      if rest = [] then some (y,f.message) else none := by
  have n := reads_number c bits width back
  have s := reads_said c bits width back
  have b : (samplePhase c bits zcols).Backs True := by
    simp +contextual [samplePhase,Phase.Backs,n,s,reads_next_vector _ n,reads_pair,
      length_number c bits width,length_vector c bits width]
  have h := Phase.readStream_eq _ b (y,f.message) (by simp [samplePhase,Phase.Shaped]) rest
  rw [send_plan]
  simpa only [samplePhase,Phase.messages,Format.number,Format.fixed,Format.said,Format.pair,
    List.flatten_cons,List.flatten_nil,List.flatMap_cons,List.flatMap_nil,List.nil_append,
    List.append_nil,List.append_assoc] using h

end Constructions.FlockTyped.Lanes
