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

section
variable {I A B O : Shape}
open Verity.Circuit (Wiring)

private def placed (p : Arithmetic.Circuit I O) :=
  let g := p.graph.filterMapAnnotations some
  let d := Dataflow.Program.Orders.filterMap some p.graph p.orders
  let e := expose g d
  ∀ s : I.Pos → Nat, (Projection.build e.1 e.2 s none).isSome = true

private theorem placedLet {p : Arithmetic.Circuit A B} {w : Wiring I A}
    {q : Arithmetic.Circuit (I.sum B) O} (hp : placed p) (hq : placed q) :
    placed (.let p w q) := by
  intro s
  specialize hp (s ∘ w.get)
  obtain ⟨⟨mid, first⟩, h⟩ := Option.isSome_iff_exists.mp hp
  obtain ⟨⟨dst, rest⟩, k⟩ := Option.isSome_iff_exists.mp (hq (Sum.elim s mid))
  let a := expose (p.graph.filterMapAnnotations some)
    (Dataflow.Program.Orders.filterMap some p.graph p.orders)
  let b := expose (q.graph.filterMapAnnotations some)
    (Dataflow.Program.Orders.filterMap some q.graph q.orders)
  change (Projection.build (.let a.1 w.get b.1) (a.2,b.2) s none).isSome = true
  erw [Projection.build]
  erw [h]
  simp only [Option.bind_eq_bind, Option.bind_some]
  erw [k]
  rfl

private theorem placedRet {w : Wiring I O} : placed (.ret w) := by
  intro s
  rfl

private theorem placedRound (h : Nat) : placed (round h) := by
  unfold round
  apply placedLet
  · intro s; rfl
  apply placedLet
  · intro s; rfl
  apply placedLet
  · intro s; rfl
  exact placedRet

private theorem placedRounds : placed (rounds n) := by
  induction n with
  | zero => exact placedRet
  | succ n ih => exact placedLet placedRet (placedLet (placedRound _) (placedLet ih placedRet))

/-- No further placement hypothesis is needed for any public round count. -/
theorem projects : ∃ net, projected n = some net := by
  obtain ⟨⟨dst, net⟩, h⟩ := Option.isSome_iff_exists.mp (placedRounds n (source n))
  unfold projected Verity.Circuit.Program.project? Dataflow.project?
  simp only [h, Option.bind_eq_bind, Option.bind_some]
  exact ⟨_,rfl⟩

private def route (p : Arithmetic.Circuit I O) (s : I.Pos → Nat) (x : I.Pos → E) :=
  let g := p.graph.filterMapAnnotations some
  let d := Dataflow.Program.Orders.filterMap some p.graph p.orders
  let e := expose g d
  describe fieldOp (fun _ => false) e.1 e.2 s x

private theorem routeLet (p : Arithmetic.Circuit A B) (w : Wiring I A)
    (q : Arithmetic.Circuit (I.sum B) O) (s : I.Pos → Nat) (x : I.Pos → E) :
    route (.let p w q) s x = do
      let (mid, a) ← route p (s ∘ w.get) (x ∘ w.get)
      let (dst, b) ← route q (Sum.elim s mid) (Sum.elim x (run p (x ∘ w.get)))
      return (dst, a ++ b) := by
  let e := expose (p.graph.filterMapAnnotations some)
    (Dataflow.Program.Orders.filterMap some p.graph p.orders)
  have h : e.1.run (m := Id) fieldOp (fun _ => false) (x ∘ w.get) = run p (x ∘ w.get) := by
    unfold e
    rw [run_expose, Dataflow.Program.run_filterMapAnnotations, run_graph]
  rw [← h]
  rfl

private theorem routeRet (w : Wiring I O) (s : I.Pos → Nat) (x : I.Pos → E) :
    route (.ret w) s x = some (s ∘ w.get, []) := by rfl

private theorem routeAt (p : Arithmetic.Circuit I O) (k : Nat) (s : I.Pos → Nat) (x : I.Pos → E) :
    route (.annotate k p) s x = some (fun _ => k,
      @Projection.deliveries _ _ _ _ I.order s (fun _ => k) x) := by rfl

omit [Zero E] [Add E] [Mul E] in
private theorem localOnly {J : Type} [Numbering J] (s : J → Nat) (x : J → E) :
    Projection.deliveries s s x = [] := by
  simp [Projection.deliveries,packet]

omit [Zero E] [Add E] [Mul E] in
private theorem bundled {X Y : Type} [a : Numbering X] [b : Numbering Y]
    (s : X → Nat) (t : Y → Nat) (d : Nat) (x : X → E) (y : Y → E) :
    Projection.deliveries (Sum.elim s t) (fun _ => d) (Sum.elim x y) =
      Projection.deliveries s (fun _ => d) x ++ Projection.deliveries t (fun _ => d) y := by
  have split : List.finRange (a.size + b.size) =
      (List.finRange a.size).map (Fin.castAdd b.size) ++ (List.finRange b.size).map (Fin.natAdd a.size) := by
    apply List.ext_getElem
    · simp
    intro i h hi
    simp [List.getElem_append]
    omega
  have left (i : Fin a.size) :
      (instNumberingSum (A := X) (B := Y)).name (i.castAdd b.size) = .inl (a.name i) :=
    Fin.addCases_left i
  have right (i : Fin b.size) :
      (instNumberingSum (A := X) (B := Y)).name (i.natAdd a.size) = .inr (b.name i) :=
    Fin.addCases_right i
  unfold Projection.deliveries
  change (List.finRange (a.size + b.size)).flatMap _ = _
  rw [split,List.flatMap_append,List.flatMap_map,List.flatMap_map]
  simp [left,right]

omit [Zero E] [Add E] [Mul E] in
private theorem issue {J : Type} [d : Numbering J] (v : J → E) (r : E) :
    Projection.deliveries (Sum.elim (fun _ : J => prover) (fun _ : Fin 1 => verifier))
      (fun _ => prover) (Sum.elim v (scalar r)) = [⟨verifier,prover,r⟩] := by
  rw [bundled,localOnly]
  rfl

def exchange (q : E × E) (r : E) : List (Delivery Nat E) :=
  [⟨prover,verifier,q.1⟩,⟨prover,verifier,q.2⟩,⟨verifier,prover,r⟩]

private theorem routeRound (h : Nat) (c z : Nat → E) (a r : E) :
    route (round h) owners (Sum.elim (tables (h+h) c z) (pair a r)) =
      some (owners, exchange (lincheckMessage h c z) r) := by
  simp only [round, routeLet, routeAt, routeRet, run, Verity.Circuit.Program.run_annotate, pure, Bind.bind, Option.bind, Pure.pure]
  simp -index only [← run.eq_def, pair, owners, getAppend, getLeft, getRight, getId, Function.comp_id, assoc,
    Sum.comp_elim, Sum.elim_comp_inl, Sum.elim_comp_inr, message_eq,localOnly]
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
    route (rounds n) (source n) (input n c z a r) =
      some (target, conversation n r (lincheckMessages n r c z)) := by
  induction n generalizing c z a with
  | zero =>
    rw [rounds,routeRet]
    simp -index only [source, target, owners, Inputs, width, getAppend, getLeft, getRight, getId, Function.comp_id, assoc,
      Sum.comp_elim, Sum.elim_comp_inl, Sum.elim_comp_inr]
    rfl
  | succ n ih =>
    rw [rounds]
    simp only [input, source, owners, split, routeLet, routeRet, run, Verity.Circuit.Program.run_ret, Verity.Circuit.Program.feed, Option.bind_eq_bind, Option.bind_some,
      Inputs, width]
    simp -index only [← run.eq_def, getAppend, getLeft, getRight, getId, Function.comp_id, assoc,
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
  plan fieldOp (fun _ => false) (p.graph.filterMapAnnotations some)
    (source n) x (some target) (Dataflow.Program.Orders.filterMap some p.graph p.orders)

/-- All and only the two evaluations and the challenge, in that order,
per round. No table or final claim crosses the boundary. -/
theorem deliveries_eq (c z : Nat → E) (claim : E) (r : Fin n → E) :
    deliveries n (input n c z claim r) = conversation n r (lincheckMessages n r c z) := by
  have h := routeRounds n c z claim r
  unfold route at h
  unfold deliveries plan
  simp only [h, localOnly, List.append_nil]

section
variable {net : Network (Instruction Gate GatesOnly) (source n) target}
  (built : projected n = some net)
include built

theorem interrupted (c z : Nat → E) (claim : E) (r : Fin n → E)
    (allow : Delivery Nat E → Bool) :
    let peers := Projection.start net fieldOp (fun _ => false) (input n c z claim r)
    let trace := conversation n r (lincheckMessages n r c z)
    (executePrefix peers (trace.map Delivery.src) allow).1 = trace.takeWhile allow := by
  unfold projected Verity.Circuit.Program.project? at built
  rw [← deliveries_eq n c z claim r]
  exact project_delivered fieldOp (fun _ => false) built _ allow

theorem completed (c z : Nat → E) (claim : E) (r : Fin n → E) (who : Nat) :
    let x := input n c z claim r
    let result := Sum.elim (tables 64 (lincheckFold n r c) (lincheckFold n r z))
      (scalar (lincheckRounds r claim (lincheckMessages n r c z)))
    Follows who (Projection.start net fieldOp (fun _ => false) x who)
      (conversation n r (lincheckMessages n r c z)) (localValues target result who) := by
  have h := (rounds n).project_correct some fieldOp (fun _ => false) built (input n c z claim r) who
  rw [run_graph, rounds_eq] at h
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
  simp -index only [getAppend,getLeft,getRight,getId,Function.comp_id,assoc,
    Sum.comp_elim,Sum.elim_comp_inl,Sum.elim_comp_inr]

private theorem routeSession (constants : K.Pos → E) (data : P.Pos → E)
    (a b : E) (coeff : Nat → E) (α β : E) (r : Fin n → E) (last : E) (c z : Nat → E)
    (hp : run prepare (Sum.elim (pair α β) data) = tables (width n) c z) :
    route (lincheckProgram n prepare skip) (sessionSource n)
        (sessionInput n constants data a b coeff α β r last) =
      some (sessionTarget, transcript n r (lincheckMessages n r c z)
        (fun i => lincheckFold n r z i.val) α β last) := by
  simp only [lincheckProgram,sessionInput,sessionSource,wires,routeLet,routeAt,routeRet,run,
    Verity.Circuit.Program.run_ret,Verity.Circuit.Program.run_annotate,Verity.Circuit.Program.feed,
    Option.bind_eq_bind,Option.bind_some]
  simp -index only [← run.eq_def,owners,getAppend,getLeft,getRight,getId,Function.comp_id,assoc,
    Sum.comp_elim,Sum.elim_comp_inl,Sum.elim_comp_inr,hp,initial_eq]
  erw [sameOwner (X := Scalar.Pos) (Y := Fin n) verifier]
  erw [routeRounds n c z (a * α + b + β) r, rounds_eq n c z (a * α + b + β) r]
  simp only [Option.bind_some,pure,Pure.pure,target,owners,tables,Sum.elim_comp_inl,
    Sum.elim_comp_inr,List.nil_append,List.append_nil]
  simp -index only [constWire,sameOwner,sessionTarget,owners,localOnly,bundled,List.nil_append,
    List.append_nil,transcript,List.append_assoc]
  erw [release skip constants _ coeff last]
  rfl

local instance : Numbering Final.Pos := Final.order

def phasePlan (x : (Start P K n).Pos → E) :=
  let p := lincheckProgram n prepare skip
  plan fieldOp (fun _ => false) (p.graph.filterMapAnnotations some)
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
  simp only [h,localOnly,List.append_nil]

theorem phaseInterrupted {net : Network (Instruction Gate GatesOnly)
    (sessionSource (K := K) (P := P) n) sessionTarget}
    (built : (lincheckProgram n prepare skip).project? some (sessionSource n) sessionTarget = some net)
    (x : (Start P K n).Pos → E) (allow : Delivery Nat E → Bool) :
    let peers := Projection.start net fieldOp (fun _ => false) x
    let trace := phasePlan n prepare skip x
    (executePrefix peers (trace.map Delivery.src) allow).1 = trace.takeWhile allow := by
  unfold Verity.Circuit.Program.project? at built
  exact project_delivered fieldOp (fun _ => false) built x allow

theorem phaseCompleted {net : Network (Instruction Gate GatesOnly)
    (sessionSource (K := K) (P := P) n) sessionTarget}
    (built : (lincheckProgram n prepare skip).project? some (sessionSource n) sessionTarget = some net)
    (x : (Start P K n).Pos → E) (who : Nat) :
    Follows who (Projection.start net fieldOp (fun _ => false) x who)
      (phasePlan n prepare skip x) (localValues sessionTarget (run (lincheckProgram n prepare skip) x) who) := by
  have h := (lincheckProgram n prepare skip).project_correct some fieldOp (fun _ => false) built x who
  rw [run_graph] at h
  exact h
end
section
open Verity.Circuit.Shape (axis)
variable {I O : Shape}

private def here (party : Nat) (p : Arithmetic.Circuit I O) :=
  localTo party (p.graph.filterMapAnnotations some)

private theorem atParty (party : Nat) (p : Arithmetic.Circuit I O) (h : here party p = true) :
    placed (.annotate party p) := by
  intro s
  let g := p.graph.filterMapAnnotations some
  let d := Dataflow.Program.Orders.filterMap some p.graph p.orders
  change (Projection.build (.annotate party g) (I.order,O.order,d) s none).isSome = true
  erw [Projection.build]
  change localTo party g = true at h
  simp [h]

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
  have h : placed (checked S) := by
    unfold checked lincheckProgram
    apply placedLet placedRet
    apply placedLet (atParty _ _ (preparedHere S))
    apply placedLet
    · intro s; rfl
    apply placedLet (placedRounds _)
    apply placedLet placedRet
    apply placedLet
    · intro s; rfl
    apply placedLet
    · intro s; rfl
    exact placedRet
  obtain ⟨⟨dst, net⟩, ht⟩ := Option.isSome_iff_exists.mp (h (sessionSource _))
  unfold Verity.Circuit.Program.project?
  unfold Dataflow.project?
  simp only [ht, Option.bind_eq_bind, Option.bind_some]
  exact ⟨_,rfl⟩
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

end Constructions.FlockTyped.Linear
