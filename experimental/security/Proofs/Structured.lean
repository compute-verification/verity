module

public import verity.circuits.Traversal
public import verity.circuits.Combinators
public import security.Proofs.Unroll
public import security.Proofs.Index
public import security.Proofs.Projection

/-! Theorems on the same finite programs that are serialized. -/
@[expose] public section
set_option autoImplicit false
namespace Verity.Circuit.Program
open Verity.Program (Word)
variable {Op : Nat → Type} [GateCodec Op] {I O : Shape} {V L : Type}

/-- A leaf consumes exactly one decision per test. No strict extension
    of its decision sequence denotes another leaf. -/
theorem unroll_leaf {p : Program Op I O} {ports : List O.Pos} {a : Word}
    {c : CircuitDescription Op} (path : p.unroll ports a = some c) :
    c.tests.length = a.length ∧ ∀ {b d}, p.unroll ports b = some d → a <+: b → a = b := by
  rw [unroll_eq] at path
  refine ⟨(Verity.Program.unroll_path path).1, ?_⟩
  intro b d next pre
  rw [unroll_eq] at next
  exact (Verity.Program.unroll_prefix path next pre).2

/-- The direct traversal recovers exactly the circuit for the decisions of
    every execution. Its converse also checks inputs and gates. -/
theorem execute_iff [BooleanValue V] (eval : ∀ {n}, Op n → (Fin n → V) → V)
    {p : Program Op I O} {ports : List O.Pos} {x : I.Pos → V} {c : Computation Op V} :
    p.execute eval ports x = some c ↔
      c.decisionBits?.bind (p.unroll ports) = some c.circuit ∧
      c.inputs = List.ofFn (x ∘ I.order.name) ∧ c.Valid eval := by
  rw [execute_eq,Verity.Program.execute_iff,funext (unroll_eq p ports),List.append_nil]
  rfl

/-- A proposed execution must justify the particular decisions supplied,
    even if another sequence of decisions yields the same circuit. -/
theorem verify_iff [BooleanValue V] (eval : ∀ {n}, Op n → (Fin n → V) → V)
    {p : Program Op I O} {ports : List O.Pos} {x : I.Pos → V} {c : Computation Op V}
    {d : Word} (path : p.unroll ports d = some c.circuit) :
    (p.execute eval ports x = some c ∧ c.decisionBits? = some d) ↔
      c.inputs = List.ofFn (x ∘ I.order.name) ∧ c.Valid eval ∧
      c.decisions = d.map BooleanValue.flag := by
  rw [execute_iff eval]
  constructor
  · exact fun ⟨⟨_,inputs,valid⟩,word⟩ => ⟨inputs,valid,Verity.Program.flags_iff.mp word⟩
  · rintro ⟨inputs,valid,decisions⟩
    have word : c.decisionBits? = some d := Verity.Program.flags_iff.mpr decisions
    exact ⟨⟨by rw [word]; exact path,inputs,valid⟩,word⟩

/-- The index keeps the same input coordinates and numeric tags. -/
theorem buildIndex_correct (eval : ∀ {n}, Op n → (Fin n → Bool) → Bool)
    (p : Program Op I O) (select : Nat → Bool)
    {l : Dataflow.CircuitIndex Op I.Pos O.Pos Nat} (h : p.buildIndex select = .ok l)
    (x : I.Pos → Bool) :
    (Dataflow.recordGates @eval p.graph x).2.toList = List.ofFn l.gates.get ∧
    ∀ i, (Dataflow.recordGates @eval p.graph x).1 i = (l.output i,p.graph.evalBits @eval x i) := by
  rw [buildIndex_eq] at h
  exact Dataflow.Program.buildIndex_correct @eval p.graph select p.orders h x

open Dataflow.Projection Endpoint
section
variable [DecidableEq L] {A B : Shape}

/-- Projection can assign every intermediate result for any input ownership. -/
def Projectable (location : Nat → Option L) (p : Program Op I O) :=
  let g := p.graph.filterMapAnnotations location
  let d := Dataflow.Program.Orders.filterMap location p.graph p.orders
  let e := expose g d
  ∀ s : I.Pos → L, (Dataflow.Projection.build e.1 e.2 s none).isSome = true

variable {location : Nat → Option L}

theorem Projectable.let {p : Program Op A B} {w : Wiring I A}
    {q : Program Op (I.sum B) O} (hp : Projectable location p) (hq : Projectable location q) :
    Projectable location (.let p w q) := by
  intro s
  specialize hp (s ∘ w.get)
  obtain ⟨⟨mid, first⟩, h⟩ := Option.isSome_iff_exists.mp hp
  obtain ⟨⟨dst, rest⟩, k⟩ := Option.isSome_iff_exists.mp (hq (Sum.elim s mid))
  let a := expose (p.graph.filterMapAnnotations location)
    (Dataflow.Program.Orders.filterMap location p.graph p.orders)
  let b := expose (q.graph.filterMapAnnotations location)
    (Dataflow.Program.Orders.filterMap location q.graph q.orders)
  change (Dataflow.Projection.build (.let a.1 w.get b.1) (a.2,b.2) s none).isSome = true
  erw [Dataflow.Projection.build]
  erw [h]
  simp only [Option.bind_eq_bind, Option.bind_some]
  erw [k]
  rfl

theorem Projectable.ret {w : Wiring I O} : Projectable (Op := Op) location (.ret w) := by
  intro s
  rfl

/-- A local body can be placed at its owner for every assignment of its inputs. -/
theorem Projectable.annotate (p : Program Op I O) {tag : Nat} {owner : L}
    (placed : location tag = some owner)
    (h : localTo owner (p.graph.filterMapAnnotations location) = true) :
    Projectable location (.annotate tag p) := by
  intro s
  let g := p.graph.filterMapAnnotations location
  let d := Dataflow.Program.Orders.filterMap location p.graph p.orders
  simp only [graph_annotate, Dataflow.Program.filterMapAnnotations,
    Dataflow.Program.Orders.filterMap]
  rw [placed]
  change (Dataflow.Projection.build (.annotate owner g) (I.order,O.order,d) s none).isSome = true
  erw [Dataflow.Projection.build]
  change localTo owner g = true at h
  simp [h]

theorem Projectable.project {p : Program Op I O} (h : p.Projectable location)
    (src : I.Pos → L) (dst : O.Pos → L) : ∃ net, p.project? location src dst = some net := by
  obtain ⟨⟨mid, net⟩, ok⟩ := Option.isSome_iff_exists.mp (h src)
  unfold project? Dataflow.project?
  simp only [ok, Option.bind_eq_bind, Option.bind_some]
  exact ⟨_,rfl⟩

/-- The part of the delivery plan before the results are sent to their destinations.
    As with Projection.plan, use this description with a successful projection. -/
def route (location : Nat → Option L) (eval : ∀ {n}, Op n → (Fin n → V) → V)
    (test : V → Bool) (p : Program Op I O) (s : I.Pos → L) (x : I.Pos → V) :=
  let g := p.graph.filterMapAnnotations location
  let d := Dataflow.Program.Orders.filterMap location p.graph p.orders
  let e := expose g d
  describe (interpret eval) test e.1 e.2 s x

variable {eval : ∀ {n}, Op n → (Fin n → V) → V} {test : V → Bool}

theorem route_let (p : Program Op A B) (w : Wiring I A)
    (q : Program Op (I.sum B) O) (s : I.Pos → L) (x : I.Pos → V) :
    route location @eval test (.let p w q) s x = do
      let (mid, a) ← p.route location @eval test (s ∘ w.get) (x ∘ w.get)
      let (dst, b) ← q.route location @eval test (Sum.elim s mid)
        (Sum.elim x (p.run @eval test (x ∘ w.get)))
      return (dst, a ++ b) := by
  let e := expose (p.graph.filterMapAnnotations location)
    (Dataflow.Program.Orders.filterMap location p.graph p.orders)
  have h : e.1.run (m := Id) (interpret @eval) test (x ∘ w.get) =
      p.run @eval test (x ∘ w.get) := by
    unfold e
    rw [run_expose, Dataflow.Program.run_filterMapAnnotations, run_graph]
  rw [← h]
  rfl

theorem route_ret (w : Wiring I O) (s : I.Pos → L) (x : I.Pos → V) :
    route location @eval test (.ret w) s x = some (s ∘ w.get, []) := by rfl

theorem route_annotate (p : Program Op I O) (k : Nat) (s : I.Pos → L) (x : I.Pos → V) :
    route location @eval test (.annotate k p) s x =
      match location k with
      | none => p.route location @eval test s x
      | some l => some (fun _ => l, @deliveries _ _ _ _ I.order s (fun _ => l) x) := by
  unfold route
  simp only [graph_annotate, Dataflow.Program.Orders.filterMap, Dataflow.Program.filterMapAnnotations]
  cases location k <;> rfl

end

/-- Projection uses only the placement annotations. Its delivery plan and
    local outputs refer to the original graph, including unused arguments. -/
theorem project_correct [DecidableEq L] (p : Program Op I O)
    (location : Nat → Option L)
    (eval : ∀ {A B}, Instruction Op GatesOnly A B → (A → V) → B → V) (test : V → Bool)
    {src : I.Pos → L} {out : O.Pos → L} {net : Network (Instruction Op GatesOnly) src out}
    (h : p.project? location src out = some net) (x : I.Pos → V) (l : L) :
    letI := O.order
    Follows l ((net l).run (handle eval) test (localValues src x l))
      (plan eval test (p.graph.filterMapAnnotations location) src x (some out)
        (Dataflow.Program.Orders.filterMap location p.graph p.orders))
      (localValues out (p.graph.run (m := Id) eval test x) l) := by
  letI := O.order
  have r := Dataflow.project_correct eval test (g := p.graph.filterMapAnnotations location)
    (orders := Dataflow.Program.Orders.filterMap location p.graph p.orders) h x l
  rwa [Dataflow.Program.run_filterMapAnnotations] at r

end Verity.Circuit.Program
