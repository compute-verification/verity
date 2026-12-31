module

public import constructions.FlockTyped.ZerocheckResult
public import constructions.FlockTyped.FieldMessages
public import security.Proofs.Structured

/-! Delivery order of zerocheck. The first challenge need not contain any
fields. Each round sends two fields before releasing the next challenge. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Zerocheck
open Verity Verity.Dataflow Verity.Dataflow.Projection Endpoint Arithmetic Linear
open Verity.Circuit (Wiring)
open Verity.Circuit.Shape (axis)
open Verity.Circuit.Program (route route_let route_ret route_placed deliveries_axis)
variable {E : Type} [Zero E] [Add E] [Mul E] [OfNat E 1] [Inv E]

private def stateOwner (n : Nat) : (State n).Pos → Nat :=
  Sum.elim (fun _ => Linear.prover)
    (Sum.elim (fun _ => Linear.prover) (Sum.elim (fun _ => Linear.prover) (fun _ => Linear.verifier)))

private def resultOwner (n : Nat) : (Pair.sum ((axis n).sum Scalar)).Pos → Nat :=
  Sum.elim (fun _ => Linear.prover) (owners (A := axis n) (B := Scalar))

omit [OfNat E 1] [Inv E] in
private theorem runPlaced {I O : Verity.Circuit.Shape} (k : Nat) (p : Arithmetic.Circuit I O) (v : I.Pos → E) :
    run (E := E) (Verity.Circuit.Program.annotate k p) v = run p v := rfl

private theorem route_rounds (n : Nat) (a b : Nat → E) (x r : Fin n → E) (s : E) :
    route some eval (fun _ => false) (rounds n) (stateOwner n) (state n a b x r s) =
      some (resultOwner n, Linear.conversation n r (zerocheckMessages n x r a b)) := by
  induction n generalizing a b s with
  | zero =>
    rw [rounds,route_ret]
    simp -index only [stateOwner,resultOwner,owners,Wiring.get_append,Wiring.get_left_eq,Wiring.get_right_eq,
      Wiring.get_id_eq,Function.comp_id,Linear.assoc,Sum.comp_elim,Sum.elim_comp_inl,Sum.elim_comp_inr]
    simp only [Function.comp_def]
    rfl
  | succ n ih =>
    let xt := fun i : Fin n => x i.succ
    let rt := fun i : Fin n => r i.succ
    let q := zerocheckMessageAt n xt a b
    let next := zerocheckRound (x 0) s q (r 0)
    have strip := splitDraws x r
    rw [rounds]
    simp only [stateOwner,state,Linear.split,wires,route_let,route_ret,Verity.Circuit.Program.run_ret,
      Verity.Circuit.Program.feed,Option.bind_eq_bind,Option.bind_some]
    simp -index only [← run.eq_def,Wiring.get_append,Wiring.get_left_eq,Wiring.get_right_eq,
      Wiring.get_id_eq,Function.comp_id,Linear.assoc,Sum.comp_elim,Sum.elim_comp_inl,
      Sum.elim_comp_inr,split_eq,strip,adjacent_eq]
    have hq := quadratic_eq n xt a b
    have hu := step_eq q (x 0) (r 0) s
    have hf := fold_eq n (r 0) a b
    have hr := ih (halveLow (r 0) a) (halveLow (r 0) b) xt rt next
    dsimp only at hq
    dsimp only [coordinate,draw] at hu
    dsimp only [state,stateOwner] at hr
    simp -index only [adjacent,route_ret,Verity.Circuit.Program.route_annotate,
      State,Draws,runPlaced,Option.bind_some,constWire,Sum.elim_lam_const_lam_const]
    have copy (v : Scalar.Pos → E) : run (wires Scalar) v = v := by
      simp only [wires,run,Verity.Circuit.Program.run_ret,Verity.Circuit.Program.inputs_id]
    unfold wires at copy
    rw [hq,hu]
    simp only [pair,Sum.elim_comp_inl,Sum.elim_comp_inr,copy,hf]
    rw [hr]
    simp only [Option.bind_some,pure,Pure.pure,List.append_nil,List.nil_append]
    simp -index only [resultOwner,owners,Sum.elim_comp_inl,Sum.elim_comp_inr,
      Sum.elim_lam_const_lam_const,constWire,deliveries_self,List.nil_append]
    simp only [Linear.conversation,List.finRange_succ,List.flatMap_cons,List.flatMap_map]
    rfl

omit [Zero E] [Add E] [Mul E] [OfNat E 1] [Inv E] in
private theorem rowsSent (a b : Fin 64 → E) :
    @Projection.deliveries Nat _ _ _ (Tables 64).order (fun _ => Linear.prover)
      (fun _ => Linear.verifier) (Sum.elim a b) =
      (List.ofFn a ++ List.ofFn b).map (fun v => ⟨Linear.prover,Linear.verifier,v⟩) := by
  letI := (axis 64).order
  have h := deliveries_sum (fun _ : (axis 64).Pos => Linear.prover) (fun _ : (axis 64).Pos => Linear.prover)
    Linear.verifier a b
  rw [Sum.elim_lam_const_lam_const] at h
  rw [List.map_append]
  exact h.trans (congr (congrArg List.append (deliveries_axis (show Linear.prover ≠ Linear.verifier by decide) a))
    (deliveries_axis (show Linear.prover ≠ Linear.verifier by decide) b))

variable (S : Constraints) (pinned : Fin 7 → E) (ch : ZerocheckCoins E S)
  (nodes : Fin 64 → E) (scale : E) (skip : SkipDomain E) (z : Table S)

/-- Exact delivery order from arbitrary indicator tables. The calibration of
the interpolation weights affects values checked locally, not the schedule. -/
theorem zero_plan (a b c : Nat → E)
    (bits : traceBits S z = matrices (S.m-6) a b c) :
    let x := outerPoint pinned ch.outer
    let t := zerocheckTables (weights nodes scale 1) skip.nodes x ch.z ch.ρ a b c
    let m : ZerocheckResponse E S := ⟨t.2.1.1,t.2.1.2,t.2.2.1,t.1.1,t.1.2⟩
    let samples := prepare nodes scale skip S z
    (session (S.m-6)).deliveryPlan some eval (fun _ => false) (source _) (target _)
      (inputsFor nodes scale skip pinned S z ch (fun (i,j) => samples[i] j)) =
      Constructions.FlockTyped.Network.zeroLog S m ch := by
  let n := S.m-6
  let x := outerPoint pinned ch.outer
  let w := weights nodes scale 1
  let u := fun i j => extend (w (skip.nodes i)) a j * extend (w (skip.nodes i)) b j
  let v := fun i => extend (w (skip.nodes i)) c
  let ab := fun i => sum (2^n) fun j => eqAt x j * u i j
  let third := fun i => sum (2^n) fun j => eqAt x j * v i j
  let s := skipRound rowDot (skip.vanishing ch.z) (skip.other ch.z) ab third
  let left := extend (w ch.z) a
  let right := extend (w ch.z) b
  have samples : (fun (i,j) => (prepare nodes scale skip S z)[i] j) =
      fun (i,j) => tables (2^n) (u i) (v i) j := prepare_eq S nodes scale skip z a b c bits
  dsimp only
  rw [samples]
  unfold inputsFor
  rw [bits]
  apply Verity.Circuit.Program.deliveryPlan_of_route
  unfold session source
  simp -index only [Columns,Verity.Circuit.Shape.batch,owners,route_let,route_ret,Verity.Circuit.Program.route_annotate,
    pure,Pure.pure,Bind.bind,Option.bind]
  simp -index only [← run.eq_def,Wiring.get_append,Wiring.get_left_eq,Wiring.get_right_eq,
    Wiring.get_id_eq,Function.comp_id,Linear.assoc,Sum.comp_elim,Sum.elim_comp_inl,
    Sum.elim_comp_inr,runPlaced,constWire,Sum.elim_lam_const_lam_const]
  have copy (I : Verity.Circuit.Shape) (t : I.Pos → E) : run (wires I) t = t := by
    simp [wires,run,Verity.Circuit.Program.run_ret,Verity.Circuit.Program.inputs_id]
  simp -index only [basis,matrices,Sum.elim_comp_inl,Sum.elim_comp_inr,copy,outer_eq]
  have h1 := interpolate_eq nodes scale (1:E) ch.z
  unfold basis pair at h1
  simp only [pair,Sum.elim_comp_inl,Sum.elim_comp_inr,h1]
  have cr := Verity.Circuit.Program.route_annotate (location := some) (eval := eval (E := E))
    (test := fun _ => false) (collapse (2^(S.m-6)) 64) Linear.prover
  have cv := runPlaced (E := E) Linear.prover (collapse (2^(S.m-6)) 64)
  dsimp only [Columns,Verity.Circuit.Shape.batch] at cr cv
  simp -index only [cr,cv,Sum.elim_lam_const_lam_const]
  have cl := extend_eq n (w ch.z) a
  have cr' := extend_eq n (w ch.z) b
  dsimp only [Columns,Verity.Circuit.Shape.batch,w] at cl cr'
  have hrows := rows_eq n x u v
  have hs := start_eq ab third (skip.vanishing ch.z) (skip.other ch.z)
  unfold pair at hs
  dsimp only [n,x] at cl cr' hrows
  dsimp only [ab,third,x,n] at hs
  simp -index only [n,cl,cr',hrows,hs,Sum.elim_comp_inl,Sum.elim_comp_inr,deliveries_self,List.nil_append,List.append_nil]
  have plan := route_rounds n left right x ch.ρ s
  have endValues := rounds_eq n left right x ch.ρ s
  dsimp only [state,stateOwner,tables,n,left,right,s,w,ab,third,x] at plan endValues
  simp -index only [plan,endValues,resultOwner,target,owners,Sum.elim_comp_inl,Sum.elim_comp_inr,
    Sum.elim_lam_const_lam_const,deliveries_sum,deliveries_self,List.append_nil,List.nil_append]
  have outerList : List.ofFn (fun i : Fin (S.m-6-7) => ch.outer ⟨i.val,by omega⟩) = List.ofFn ch.outer := by
    apply List.ext_getElem
    · simp only [List.length_ofFn]; omega
    intro i hi hj
    simp only [List.getElem_ofFn]
  have ho := deliveries_axis (show Linear.verifier ≠ Linear.prover by decide)
    (fun i : Fin (S.m-6-7) => ch.outer ⟨i.val,by omega⟩)
  rw [outerList] at ho
  erw [deliveries_self,ho,rowsSent ab third]
  simp only [Constructions.FlockTyped.Network.zeroLog,List.nil_append,List.append_assoc]
  rfl

end Constructions.FlockTyped.Zerocheck
