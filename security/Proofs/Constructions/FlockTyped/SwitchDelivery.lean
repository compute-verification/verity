module

public import constructions.FlockTyped.RingSwitchChecked
public import constructions.FlockTyped.FieldMessages
public import security.Proofs.Structured

/-! Each claim uses the same table. The values and owners of that table
are unchanged across the batch. Only the slices and challenges cross. -/
@[expose] public section
set_option autoImplicit false

namespace Constructions.FlockTyped.Switch
open Verity Verity.Dataflow Verity.Dataflow.Projection Endpoint Arithmetic Linear
open Verity.Circuit (Wiring)
open Verity.Circuit.Program (route route_let route_ret deliveryPlan deliveries_axis route_mapWith)
open Verity.Circuit.Shape (axis)
variable {E : Type}

variable [Zero E] [Add E] [Mul E] [Std.Associative (α := E) (· + ·)]
  [Std.LawfulIdentity (· + ·) (0 : E)]

private theorem claim_route {d : Nat} (bits : (Bits d).Pos → E) (e : Fin d → E) (w : Fin 128 → E) (r : Fin 7 → E) :
    let s := run (collapse 128 d) (Sum.elim e bits)
    route some eval (fun _ => false) (oneClaim d)
      (Sum.elim (fun _ => Linear.prover) (owners (A := axis d) (B := Slices.sum Point)))
      (Sum.elim bits (Sum.elim e (Sum.elim w r))) =
    some (owners (A := Slices.sum Point) (B := Slices.sum Scalar),
      (List.ofFn s).map (fun t => ⟨Linear.prover,Linear.verifier,t⟩) ++
      (List.ofFn r).map (fun t => ⟨Linear.verifier,Linear.prover,t⟩)) := by
  intro s
  unfold oneClaim
  open Verity.Circuit.Program in
    erw [route_placed (location := some) rfl,route_placed (location := some) rfl,route_placed (location := some) rfl,route_ret]
  open Verity.Circuit.Program in
    simp -index only [Query,Columns,Verity.Circuit.Shape.batch,Bits,Slices,Point,inputs_pair,inputs_left,inputs_right,inputs_id,
      Sum.elim_inl,Sum.elim_inr,owners,pure,Pure.pure,Bind.bind,Option.bind]
  simp -index only [Wiring.get_append,Wiring.get_left_eq,Wiring.get_right_eq,Wiring.get_id_eq,Function.comp_id,assoc,Sum.comp_elim,Sum.elim_comp_inl,Sum.elim_comp_inr,List.append_nil]
  have h := read_eq s w r
  unfold run at h
  erw [h]
  simp -index only [Function.comp_def,Sum.elim_lam_const_lam_const,deliveries_self,deliveries_sum,List.append_nil,
    Sum.elim_inl]
  erw [deliveries_self]
  refine congrArg (fun a => some (_,a)) ?_
  refine (List.nil_append _).trans ?_
  exact congr (congrArg List.append (deliveries_axis (show Linear.prover ≠ Linear.verifier by decide) s))
    (deliveries_axis (show Linear.verifier ≠ Linear.prover by decide) r)

theorem exchange_route {k d : Nat} (bits : (Bits d).Pos → E) (e : Fin k → Fin d → E)
    (w : Fin k → Fin 128 → E) (r : Fin k → Fin 7 → E) (batch : Fin k → E) :
    let s := fun i => run (collapse 128 d) (Sum.elim (e i) bits)
    route some eval (fun _ => false) (exchange k d) (source k d)
      (Sum.elim bits (Sum.elim (fun (i,j) => Sum.elim (e i) (Sum.elim (w i) (r i)) j) batch)) =
    some (target k, (List.finRange k).flatMap (fun i =>
      (List.ofFn (s i)).map (fun t => ⟨Linear.prover,Linear.verifier,t⟩) ++
      (List.ofFn (r i)).map (fun t => ⟨Linear.verifier,Linear.prover,t⟩)) ++
      (List.ofFn batch).map (fun t => ⟨Linear.verifier,Linear.prover,t⟩)) := by
  intro s
  have mapped := route_mapWith (n := k)
    (p := oneClaim d) (s := fun _ => Linear.prover) (u := bits)
    (src := fun _ => owners (A := axis d) (B := Slices.sum Point))
    (x := fun i => Sum.elim (e i) (Sum.elim (w i) (r i)))
    (dst := fun _ => owners (A := Slices.sum Point) (B := Slices.sum Scalar))
    (location := some) (eval := eval) (test := fun _ => false)
    (log := fun i => (List.ofFn (s i)).map (fun t => ⟨Linear.prover,Linear.verifier,t⟩) ++
      (List.ofFn (r i)).map (fun t => ⟨Linear.verifier,Linear.prover,t⟩))
    (fun i => claim_route bits (e i) (w i) (r i))
  unfold exchange source
  erw [route_let]
  simp -index only [Verity.Circuit.Shape.batch,Wiring.get_append,Wiring.get_left_eq,Wiring.get_right_eq,
    Wiring.get_id_eq,Function.comp_id,assoc,Sum.comp_elim,Sum.elim_comp_inl,Sum.elim_comp_inr]
  erw [mapped]
  open Verity.Circuit.Program in
    simp -index only [route_placed (location := some) rfl,route_ret,inputs_left,inputs_right,inputs_id,
      Sum.elim_inl,Sum.elim_inr,pure,Pure.pure,Bind.bind,Option.bind,List.append_nil]
  simp -index only [Wiring.get_append,Wiring.get_left_eq,Wiring.get_right_eq,Wiring.get_id_eq,
    Function.comp_id,assoc,Sum.comp_elim,Sum.elim_comp_inl,Sum.elim_comp_inr]
  erw [deliveries_axis (show Linear.verifier ≠ Linear.prover by decide) batch]
  rfl

variable [OfNat E 1]

/-- The prover sends all 128 slices before seeing the seven corresponding
challenges. The final batch crosses only after every claim. -/
theorem switch_plan (p : Packing E) (S : Constraints) (z : Table S)
    (pc vc : Fin S.claims → Claim E E S) (ch : RingSwitchCoins E S)
    (mul_zero : ∀ x : E, x * 0 = 0) (mul_one : ∀ x : E, x * 1 = x) :
    (exchange S.claims (2^(S.m-7))).deliveryPlan some eval (fun _ => false)
      (source _ _) (target _) (inputs S z pc vc ch) =
      Constructions.FlockTyped.Network.switchLog S (ringSwitch p S z pc ch).2 ch := by
  let bits : (Bits (2^(S.m-7))).Pos → E := fun (v,y) => ones (bit z) (128*y.val+v.val)
  have h := exchange_route bits (fun i y => eqAt (pc i).tail y.val)
    (fun i => switchWeight (vc i)) ch.points ch.batch
  refine (Verity.Circuit.Program.deliveryPlan_of_route h).trans ?_
  rw [ringSwitch_eq]
  simp only [Constructions.FlockTyped.Network.switchLog,bits,slices_eq S z mul_zero mul_one]

end Constructions.FlockTyped.Switch
