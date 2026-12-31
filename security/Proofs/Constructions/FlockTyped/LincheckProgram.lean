module

public import constructions.FlockTyped.LincheckChecked
public import security.Proofs.Rendezvous
public import security.Proofs.Structured

/-! Projection succeeds for arbitrary sparse constraints. The two batching
challenges precede the round exchanges. The closing challenge follows the
complete witness row. Refusal cuts the plan just before the refused field element. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Linear
open Verity Verity.Dataflow Verity.Dataflow.Projection Endpoint Arithmetic
open Verity.Circuit (Shape)
variable (n : Nat)

variable {E : Type} [Zero E] [Add E] [Mul E]
local instance : Numbering ((Tables 64).sum Scalar).Pos := ((Tables 64).sum Scalar).order

open Verity.Circuit (Wiring)
open Verity.Circuit.Program (Projectable route route_let route_ret route_annotate interpret)

section
private theorem placedRound (h : Nat) : Projectable some (round h) := by
  unfold round
  apply Projectable.let
  · exact Projectable.annotate _ rfl rfl
  apply Projectable.let
  · exact Projectable.annotate _ rfl rfl
  apply Projectable.let
  · exact Projectable.annotate _ rfl rfl
  exact Projectable.ret

private theorem placedRounds : Projectable some (rounds n) := by
  induction n with
  | zero => exact Projectable.ret
  | succ n ih => exact Projectable.let Projectable.ret (Projectable.let (placedRound _) (Projectable.let ih Projectable.ret))

/-- No further placement hypothesis is needed for any public round count. -/
theorem projects : ∃ net, projected n = some net := by
  exact (placedRounds n).project (source n) target

omit [Zero E] [Add E] [Mul E] in
private theorem issue {J : Type} [d : Numbering J] (v : J → E) (r : E) :
    Projection.deliveries (Sum.elim (fun _ : J => prover) (fun _ : Fin 1 => verifier))
      (fun _ => prover) (Sum.elim v (scalar r)) = [⟨verifier,prover,r⟩] := by
  rw [deliveries_sum,deliveries_self]
  rfl

def exchange (q : E × E) (r : E) : List (Delivery Nat E) :=
  [⟨prover,verifier,q.1⟩,⟨prover,verifier,q.2⟩,⟨verifier,prover,r⟩]

private theorem routeRound (h : Nat) (c z : Nat → E) (a r : E) :
    route some eval (fun _ => false) (round h) owners (Sum.elim (tables (h+h) c z) (pair a r)) =
      some (owners, exchange (lincheckMessage h c z) r) := by
  simp only [round, route_let, route_annotate, route_ret, Verity.Circuit.Program.run_annotate, pure, Bind.bind, Option.bind, Pure.pure]
  simp -index only [← run.eq_def, pair, owners, Wiring.get_append, Wiring.get_left_eq, Wiring.get_right_eq, Wiring.get_id_eq, Function.comp_id, assoc,
    Sum.comp_elim, Sum.elim_comp_inl, Sum.elim_comp_inr, message_eq,deliveries_self]
  erw [advance_eq a (lincheckMessage h c z).1 (lincheckMessage h c z).2 r]
  simp only [pair, Sum.elim_comp_inr]
  erw [issue (tables (h+h) c z) r]
  rfl

/-- The prescribed conversation in chronological order, before any refusal. -/
def conversation (r : Fin n → E) (q : Fin n → E × E) :=
  (List.finRange n).flatMap fun i => exchange (q i) (r i)

private theorem sameOwner {X Y : Type} (k : Nat) :
    Sum.elim (fun _ : X => k) (fun _ : Y => k) = fun _ => k := by
  funext i
  cases i <;> rfl

private theorem routeRounds (c z : Nat → E) (a : E) (r : Fin n → E) :
    route some eval (fun _ => false) (rounds n) (source n) (input n c z a r) =
      some (target, conversation n r (lincheckMessages n r c z)) := by
  induction n generalizing c z a with
  | zero =>
    rw [rounds,route_ret]
    simp -index only [source, target, owners, Inputs, width, Wiring.get_append, Wiring.get_left_eq, Wiring.get_right_eq, Wiring.get_id_eq, Function.comp_id, assoc,
      Sum.comp_elim, Sum.elim_comp_inl, Sum.elim_comp_inr]
    rfl
  | succ n ih =>
    rw [rounds]
    simp only [input, source, owners, split, route_let, route_ret, Verity.Circuit.Program.run_ret, Verity.Circuit.Program.feed, Option.bind_eq_bind, Option.bind_some,
      Inputs, width]
    simp -index only [← run.eq_def, Wiring.get_append, Wiring.get_left_eq, Wiring.get_right_eq, Wiring.get_id_eq, Function.comp_id, assoc,
      Sum.comp_elim, Sum.elim_comp_inl, Sum.elim_comp_inr, split_eq]
    erw [sameOwner (X := Scalar.Pos) (Y := Scalar.Pos) verifier]
    erw [routeRound (width n) c z a (r 0), round_eq (width n) c z a (r 0)]
    simp only [Option.bind_some, owners, Sum.elim_comp_inl, Sum.elim_comp_inr]
    erw [sameOwner (X := Scalar.Pos) (Y := Fin n) verifier]
    erw [ih (halveHigh (width n) (r 0) c) (halveHigh (width n) (r 0) z)
      (update a (lincheckMessage (width n) c z) (r 0)) (fun i => r i.succ)]
    simp only [Option.bind_some, List.append_nil, List.nil_append, pure, Pure.pure]
    rw [width_eq]
    simp only [conversation, List.finRange_succ, List.flatMap_cons, List.flatMap_map]
    rfl
end

def deliveries (x : (Inputs n).Pos → E) :=
  let p := rounds n
  plan (interpret eval) (fun _ => false) (p.graph.filterMapAnnotations some)
    (source n) x (some target) (Dataflow.Program.Orders.filterMap some p.graph p.orders)

/-- All and only the two evaluations and the challenge, in that order,
per round. No table or final claim crosses the boundary. -/
theorem deliveries_eq (c z : Nat → E) (claim : E) (r : Fin n → E) :
    deliveries n (input n c z claim r) = conversation n r (lincheckMessages n r c z) := by
  have h := routeRounds n c z claim r
  unfold route at h
  unfold deliveries plan
  simp only [h, deliveries_self, List.append_nil]

section
variable {net : Network (Instruction Gate GatesOnly) (source n) target}
  (built : projected n = some net)
include built

theorem interrupted (c z : Nat → E) (claim : E) (r : Fin n → E)
    (allow : Delivery Nat E → Bool) :
    let peers := Projection.start net (interpret eval) (fun _ => false) (input n c z claim r)
    let trace := conversation n r (lincheckMessages n r c z)
    (executePrefix peers (trace.map Delivery.src) allow).1 = trace.takeWhile allow := by
  unfold projected Verity.Circuit.Program.project? at built
  rw [← deliveries_eq n c z claim r]
  exact project_delivered (interpret eval) (fun _ => false) built _ allow

theorem completed (c z : Nat → E) (claim : E) (r : Fin n → E) (who : Nat) :
    let x := input n c z claim r
    let result := Sum.elim (tables 64 (lincheckFold n r c) (lincheckFold n r z))
      (scalar (lincheckRounds r claim (lincheckMessages n r c z)))
    Follows who (Projection.start net (interpret eval) (fun _ => false) x who)
      (conversation n r (lincheckMessages n r c z)) (localValues target result who) := by
  have h := (rounds n).project_correct some (interpret eval) (fun _ => false) built (input n c z claim r) who
  rw [Verity.Circuit.Program.run_graph, ← run.eq_def, rounds_eq] at h
  rw [← deliveries_eq n c z claim r]
  exact h
end

section
variable {P K : Shape} (prepare : Arithmetic.Circuit (Pair.sum P) (Tables (width n)))
    (skip : Arithmetic.Circuit (Scalar.sum K) Row)

def transcript (r : Fin n → E) (q : Fin n → E × E) (row : Fin 64 → E) (α β last : E) :
    List (Delivery Nat E) :=
  [⟨verifier,prover,α⟩,⟨verifier,prover,β⟩] ++ conversation n r q ++
    (List.finRange 64).map (fun i => ⟨prover,verifier,row i⟩) ++ [⟨verifier,prover,last⟩]

private theorem constWire {X Y : Type} (v : Nat) (f : X → Y) :
    (fun _ => v) ∘ f = fun _ => v := rfl

private theorem release (constants : K.Pos → E) (row : Fin 64 → E) (coeff : Nat → E) (last : E) :
    (run (finish skip) (Sum.elim row (Sum.elim (fun i => coeff i.val)
      (Sum.elim (scalar last) constants))) ∘ Sum.inr) ∘ Sum.inr = scalar last := by
  simp only [finish,run,Verity.Circuit.Program.run_let,Verity.Circuit.Program.run_ret,
    Verity.Circuit.Program.feed]
  simp -index only [Wiring.get_append,Wiring.get_left_eq,Wiring.get_right_eq,Wiring.get_id_eq,Function.comp_id,assoc,
    Sum.comp_elim,Sum.elim_comp_inl,Sum.elim_comp_inr]

private theorem routeSession (constants : K.Pos → E) (data : P.Pos → E)
    (a b : E) (coeff : Nat → E) (α β : E) (r : Fin n → E) (last : E) (c z : Nat → E)
    (hp : run prepare (Sum.elim (pair α β) data) = tables (width n) c z) :
    route some eval (fun _ => false) (lincheckProgram n prepare skip) (sessionSource n)
        (sessionInput n constants data a b coeff α β r last) =
      some (sessionTarget, transcript n r (lincheckMessages n r c z)
        (fun i => lincheckFold n r z i.val) α β last) := by
  simp only [lincheckProgram,sessionInput,sessionSource,wires,route_let,route_annotate,route_ret,
    Verity.Circuit.Program.run_ret,Verity.Circuit.Program.run_annotate,Verity.Circuit.Program.feed,
    Option.bind_eq_bind,Option.bind_some]
  simp -index only [← run.eq_def,owners,Wiring.get_append,Wiring.get_left_eq,Wiring.get_right_eq,Wiring.get_id_eq,Function.comp_id,assoc,
    Sum.comp_elim,Sum.elim_comp_inl,Sum.elim_comp_inr,hp,initial_eq]
  erw [sameOwner (X := Scalar.Pos) (Y := Fin n) verifier]
  erw [routeRounds n c z (a * α + b + β) r, rounds_eq n c z (a * α + b + β) r]
  simp only [Option.bind_some,pure,Pure.pure,target,owners,tables,Sum.elim_comp_inl,
    Sum.elim_comp_inr,List.nil_append,List.append_nil]
  simp -index only [constWire,sameOwner,sessionTarget,owners,deliveries_self,deliveries_sum,List.nil_append,
    List.append_nil,transcript,List.append_assoc]
  erw [release skip constants _ coeff last]
  rfl

local instance : Numbering Final.Pos := Final.order

def phasePlan (x : (Start P K n).Pos → E) :=
  let p := lincheckProgram n prepare skip
  plan (interpret eval) (fun _ => false) (p.graph.filterMapAnnotations some)
    (sessionSource n) x (some sessionTarget) (Dataflow.Program.Orders.filterMap some p.graph p.orders)

/-- α, β, the round exchanges, all 64 entries in order and only then the last challenge. -/
theorem phasePlan_eq (constants : K.Pos → E) (data : P.Pos → E)
    (a b : E) (coeff : Nat → E) (α β : E) (r : Fin n → E) (last : E) (c z : Nat → E)
    (hp : run prepare (Sum.elim (pair α β) data) = tables (width n) c z) :
    phasePlan n prepare skip (sessionInput n constants data a b coeff α β r last) =
      transcript n r (lincheckMessages n r c z) (fun i => lincheckFold n r z i.val) α β last := by
  have h := routeSession n prepare skip constants data a b coeff α β r last c z hp
  unfold route at h
  unfold phasePlan plan
  simp only [h,deliveries_self,List.append_nil]

theorem phaseInterrupted {net : Network (Instruction Gate GatesOnly)
    (sessionSource (K := K) (P := P) n) sessionTarget}
    (built : (lincheckProgram n prepare skip).project? some (sessionSource n) sessionTarget = some net)
    (x : (Start P K n).Pos → E) (allow : Delivery Nat E → Bool) :
    let peers := Projection.start net (interpret eval) (fun _ => false) x
    let trace := phasePlan n prepare skip x
    (executePrefix peers (trace.map Delivery.src) allow).1 = trace.takeWhile allow := by
  unfold Verity.Circuit.Program.project? at built
  exact project_delivered (interpret eval) (fun _ => false) built x allow

theorem phaseCompleted {net : Network (Instruction Gate GatesOnly)
    (sessionSource (K := K) (P := P) n) sessionTarget}
    (built : (lincheckProgram n prepare skip).project? some (sessionSource n) sessionTarget = some net)
    (x : (Start P K n).Pos → E) (who : Nat) :
    Follows who (Projection.start net (interpret eval) (fun _ => false) x who)
      (phasePlan n prepare skip x) (localValues sessionTarget (run (lincheckProgram n prepare skip) x) who) := by
  have h := (lincheckProgram n prepare skip).project_correct some (interpret eval) (fun _ => false) built x who
  rw [Verity.Circuit.Program.run_graph, ← run.eq_def] at h
  exact h
end
section
open Verity.Circuit.Shape (axis)
variable {I O : Shape}

private def here (party : Nat) (p : Arithmetic.Circuit I O) :=
  localTo party (p.graph.filterMapAnnotations some)

private theorem additions {k : Nat} {p : Arithmetic.Circuit I (axis k)}
    {w : Arithmetic.Circuit I Scalar} (hp : here prover p = true)
    (hw : here prover w = true) (js : List (Fin k)) :
    here prover (js.foldl (bump w) p) = true := by
  induction js generalizing p with
  | nil => exact hp
  | cons j js ih =>
    apply ih
    change (here prover p && (true && (here prover w && true))) = true
    rw [hp,hw]
    rfl

private theorem scatterLocal {k : Nat} (A B : Fin k → List (Fin k)) (pin : Fin k) :
    here prover (scatter A B pin) = true := by
  have rows (is : List (Fin k)) (p : Arithmetic.Circuit (BatchInputs k) (axis k))
      (h : here prover p = true) : here prover (is.foldl (insertRow A B) p) = true := by
    induction is generalizing p with
    | nil => exact h
    | cons i is ih =>
      apply ih
      exact additions (additions h (w := weighted i) rfl (A i)) rfl (B i)
  rw [scatter, Fin.foldl_eq_finRange_foldl]
  change (here prover ((List.finRange k).foldl (insertRow A B) (blank k)) && true) = true
  rw [rows _ _ rfl]
  rfl

private theorem preparedHere (S : Constraints) : here prover (prepareTables S) = true := by
  change (here prover (scatter S.rowsA S.rowsB S.pin) && true) = true
  rw [scatterLocal]
  rfl

theorem checked_projects (S : Constraints) :
    ∃ net, (checked S).project? some (sessionSource _) sessionTarget = some net := by
  have h : Projectable some (checked S) := by
    unfold checked lincheckProgram
    apply Projectable.let Projectable.ret
    apply Projectable.let (Projectable.annotate _ rfl (preparedHere S))
    apply Projectable.let
    · exact Projectable.annotate _ rfl rfl
    apply Projectable.let (placedRounds _)
    apply Projectable.let Projectable.ret
    apply Projectable.let
    · exact Projectable.annotate _ rfl rfl
    apply Projectable.let
    · exact Projectable.annotate _ rfl rfl
    exact Projectable.ret
  exact h.project (sessionSource _) sessionTarget
end

/-- The complete schedule stated directly on the mathematical response.
The folded coefficients belong to the verifier and never cross the wire. -/
theorem checked_trace [OfNat E 1] (nodes : Fin 64 → E) (scale : E) (S : Constraints)
    (pe ve : Evaluations E E S) (z : Table S) (ch : LincheckCoins E S) (fold : RowFold E S)
    (mul_zero : ∀ x : E, x * 0 = 0) (mul_one : ∀ x : E, x * 1 = x) :
    let m := (lincheck (weights nodes scale 1) S z pe ch).2
    phasePlan _ (prepareTables S) interpolate (inputsFor nodes scale S ve z ch (tabulate nodes scale S pe ve ch fold)) =
      transcript _ ch.rounds m.rounds m.row ch.α ch.β ch.last := by
  let l := weights nodes scale 1
  have hp := prepare_eq l S pe z ch.α ch.β mul_zero mul_one
  have h := phasePlan_eq _ (prepareTables S) interpolate (basis nodes scale 1)
    (dataFor S z (rowWeights l S pe) (eqTable (S.outer pe.ρ))) ve.a ve.b ((fold ve.z ve.ρ ch.α ch.β ch.rounds).toArray.getD · 0)
    ch.α ch.β ch.rounds ch.last _ _ hp
  simp only [lincheck,memo_fn,lincheckTables_eq]
  exact h

/-! ## Arbitrary endpoint provers

The schedule above also constrains a prover that does not run the honest
program. On any run with this transcript, read its replies directly from
its starting endpoint. The same function works for all challenge streams.
A stopped run need only supply its delivered prefix (see `repliesTo_before`). -/

variable {n : Nat}
omit [Zero E] [Add E] [Mul E]

private theorem prior (js : List (Fin n)) (q : Fin n → E × E) (r : Fin n → E) :
    let t := js.flatMap fun i => exchange (q i) (r i)
    receivedBy prover t = js.map r ∧ (sentBy prover t).length = 2 * js.length := by
  induction js with
  | nil => exact ⟨rfl,rfl⟩
  | cons j js ih =>
    simp [exchange,receivedBy,sentBy,prover,verifier] at ih ⊢
    exact ⟨ih.1,by omega⟩

/-- Read the two coefficients of round i from just the batching challenges
and the first i round challenges. Neither the current challenge nor any
later value is an input. The prover can be any fixed endpoint. -/
theorem round_before_challenge {A : Nat → Type} {net rest : ∀ l, Endpoint Nat E (A l)}
    {senders : List Nat} {allow : Delivery Nat E → Bool}
    {r : Fin n → E} {q : Fin n → E × E} {row : Fin 64 → E} {α β last : E}
    (ran : executePrefix net senders allow = (transcript n r q row α β last,rest))
    (i : Fin n) :
    let xs := repliesTo (net prover) (α :: β :: ((List.finRange n).take i.val).map r)
    xs[2*i.val]? = some (verifier,(q i).1) ∧ xs[2*i.val+1]? = some (verifier,(q i).2) := by
  let js := (List.finRange n).take i.val
  let pre := js.flatMap fun j => exchange (q j) (r j)
  let start : List (Delivery Nat E) := [⟨verifier,prover,α⟩,⟨verifier,prover,β⟩]
  let t := start ++ pre ++ [⟨prover,verifier,(q i).1⟩,⟨prover,verifier,(q i).2⟩]
  have split : ∃ u, transcript n r q row α β last = t ++ u := by
    have eq : List.finRange n = js ++ i :: (List.finRange n).drop (i.val+1) := by
      have h := List.take_append_drop i.val (List.finRange n)
      rw [List.drop_eq_getElem_cons (by simp)] at h
      simpa [js] using h.symm
    unfold transcript conversation
    rw [eq,List.flatMap_append,List.flatMap_cons]
    simp only [t,start,pre,List.append_assoc,List.cons_append,List.nil_append]
    unfold exchange
    exact ⟨_,rfl⟩
  obtain ⟨u,hu⟩ := split
  rw [hu] at ran
  have pref := repliesTo_before ran prover
  have h := prior js q r
  change receivedBy prover pre = _ ∧ (sentBy prover pre).length = _ at h
  have ins : receivedBy prover t = α :: β :: js.map r := by
    rw [← h.1]
    simp [t,start,receivedBy,List.filterMap_append,prover,verifier]
  have outs : sentBy prover t = sentBy prover pre ++ [(verifier,(q i).1),(verifier,(q i).2)] := by
    simp [t,start,sentBy,List.filterMap_append,prover,verifier]
  rw [ins,outs] at pref
  obtain ⟨more,eq⟩ := pref
  have len : (sentBy prover pre).length = 2*i.val := by
    rw [h.2]; simp [js,Nat.min_eq_left (Nat.le_of_lt i.isLt)]
  intro xs
  change _ = xs at eq
  rw [← eq,List.append_assoc,← len,List.getElem?_append_right (Nat.le_refl _),
    List.getElem?_append_right (Nat.le_succ _)]
  simp

/-- All 64 words of the row are fixed before the closing challenge. -/
theorem row_before_challenge {A : Nat → Type} {net rest : ∀ l, Endpoint Nat E (A l)}
    {senders : List Nat} {allow : Delivery Nat E → Bool}
    {r : Fin n → E} {q : Fin n → E × E} {row : Fin 64 → E} {α β last : E}
    (ran : executePrefix net senders allow = (transcript n r q row α β last,rest)) :
    ((repliesTo (net prover) (α :: β :: (List.finRange n).map r)).drop (2*n)).take 64 =
      (List.finRange 64).map fun i => (verifier,row i) := by
  unfold transcript at ran
  have pref := repliesTo_before ran prover
  have h := prior (List.finRange n) q r
  change receivedBy prover (conversation n r q) = _ ∧ (sentBy prover (conversation n r q)).length = _ at h
  have len : (sentBy prover (conversation n r q)).length = 2*n := by rw [h.2,List.length_finRange]
  simp only [receivedBy,sentBy,List.filterMap_append,List.filterMap_cons,
    List.filterMap_nil,List.filterMap_map,Function.comp_def] at h pref len
  have ne : prover ≠ verifier := by decide
  have nil : (List.finRange 64).filterMap (fun _ => (none : Option E)) = [] := by simp
  simp [ne,nil] at pref
  obtain ⟨more,eq⟩ := pref
  rw [← h.1,← eq,List.append_assoc,← len,List.drop_left]
  exact List.take_left' (by simp)

end Constructions.FlockTyped.Linear
