module

public import constructions.FlockTyped.LincheckResult
public import security.Proofs.Rendezvous
public import security.Proofs.Structured

/-! Projection succeeds at every depth. The plan consists of two evaluations
and one challenge per round. Refusal cuts this sequence just before the
refused field element. -/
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
private theorem issue {J : Type} [d : Numbering J] (v : J → E) (r : E) :
    Projection.deliveries (Sum.elim (fun _ : J => prover) (fun _ : Fin 1 => verifier))
      (fun _ => prover) (Sum.elim v (scalar r)) = [⟨verifier,prover,r⟩] := by
  unfold Projection.deliveries
  change (List.finRange (d.size + 1)).flatMap _ = _
  rw [List.finRange_succ_last]
  have left (i : Fin d.size) :
      (instNumberingSum (A := J) (B := Fin 1)).name i.castSucc = .inl (d.name i) :=
    Fin.addCases_left i
  have last : (instNumberingSum (A := J) (B := Fin 1)).name (Fin.last d.size) = .inr 0 :=
    Fin.addCases_right (0 : Fin 1)
  simp [List.flatMap_map,left,last,packet,scalar,verifier,prover]

def exchange (q : E × E) (r : E) : List (Delivery Nat E) :=
  [⟨prover,verifier,q.1⟩,⟨prover,verifier,q.2⟩,⟨verifier,prover,r⟩]

private theorem routeRound (h : Nat) (c z : Nat → E) (a r : E) :
    route (round h) owners (Sum.elim (tables (h+h) c z) (pair a r)) =
      some (owners, exchange (lincheckMessage h c z) r) := by
  simp only [round, routeLet, routeAt, routeRet, runAt, pure, Bind.bind, Option.bind, Pure.pure]
  simp -index only [pair, owners, getAppend, getLeft, getRight, getId, Function.comp_id, assoc,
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
    simp only [input, source, owners, split, routeLet, routeRet, runRet, Option.bind_eq_bind, Option.bind_some,
      Inputs, width]
    simp -index only [getAppend, getLeft, getRight, getId, Function.comp_id, assoc,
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

end Constructions.FlockTyped.Linear
