module

public import verity.circuits.Traversal
public import verity.circuits.Combinators
public import security.Proofs.Unroll
public import security.Proofs.Index
public import security.Proofs.Rendezvous

/-! Theorems on the same finite programs that are serialized. -/
@[expose] public section
set_option autoImplicit false
namespace Verity.Circuit.Program
open Verity.Program (BitOp Word)
variable {Op : Nat → Type} [GateCodec Op] {I O : Shape} {V L : Type}

/-- The direct traversal recovers exactly the circuit and tested partial
    trace of every execution. Its converse also checks inputs and gates. -/
theorem execute_iff [BooleanValue V] (eval : ∀ {n}, Op n → (Fin n → V) → V)
    {p : Program Op I O} {ports : List O.Pos} {x : I.Pos → V} {c : Computation Op V} :
    p.execute eval ports x = some c ↔
      c.advice?.bind (p.unroll ports) = some ⟨c.circuit,c.circuit.tested c.trace⟩ ∧
      c.inputs = List.ofFn (x ∘ I.order.name) ∧ c.Valid eval := by
  rw [execute_eq,Verity.Program.execute_iff,funext (unroll_eq p ports),List.append_nil]
  rfl

theorem assigned_iff {p : Program Op I O} {ports : List O.Pos} {a : Word}
    {d : CircuitDescription Op} {f : d.PartialTrace}
    (built : p.unroll ports a = some ⟨d,f⟩) (i : d.Gate) :
    (f i).isSome = true ↔ i ∈ d.tests := by
  rw [unroll_eq] at built
  exact Verity.Program.assigned_iff built i

/-- The index keeps the same input coordinates and numeric tags. -/
theorem buildIndex_correct (p : Program BitOp I O) (select : Nat → Bool)
    {l : Dataflow.CircuitIndex I.Pos O.Pos Nat} (h : p.buildIndex select = .ok l)
    (x : I.Pos → Bool) :
    (Dataflow.recordGates p.graph x).2.toList = List.ofFn l.gates.get ∧
    ∀ i, (Dataflow.recordGates p.graph x).1 i = (l.output i,p.graph.evalBits x i) := by
  rw [buildIndex_eq] at h
  exact Dataflow.Program.buildIndex_correct p.graph select p.orders h x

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

private theorem build_let {I A B O L : Type} [DecidableEq L] {G : Type → Type → Type _}
    {p : Dataflow.Program G L A B} {q : Dataflow.Program G L (I ⊕ B) O}
    {w : A → I} {d : p.Orders} {e : q.Orders}
    (hp : ∀ s, (Dataflow.Projection.build p d s none).isSome = true)
    (hq : ∀ s, (Dataflow.Projection.build q e s none).isSome = true) (s : I → L) :
    (Dataflow.Projection.build (.let p w q) (d,e) s none).isSome = true := by
  obtain ⟨⟨mid, first⟩, h⟩ := Option.isSome_iff_exists.mp (hp (s ∘ w))
  obtain ⟨⟨dst, rest⟩, k⟩ := Option.isSome_iff_exists.mp (hq (Sum.elim s mid))
  erw [Dataflow.Projection.build,h]
  simp only [Option.bind_eq_bind, Option.bind_some]
  erw [k]
  rfl

private theorem scan_build {L S X Y : Type} [DecidableEq L] {G : Type → Type → Type _}
    (p : Dataflow.Program G L (S ⊕ X) (S ⊕ Y)) (d : p.Orders)
    (h : ∀ s, (Dataflow.Projection.build p d s none).isSome = true)
    (n k i : Nat) (le : i+k ≤ n) (s : Dataflow.Batch S k X → L) :
    (Dataflow.Projection.build (Dataflow.Program.scanIndexed.go (fun _ : Fin n => p) k i le)
      (orderedScanIndexed.go n p d k i le) s none).isSome = true := by
  induction k generalizing i with
  | zero => rfl
  | succ k ih =>
    refine build_let (p := p) (d := d) h ?_ s
    intro u
    refine build_let (p := Dataflow.Program.scanIndexed.go (fun _ : Fin n => p) k (i+1) (by omega))
      (d := orderedScanIndexed.go n p d k (i+1) (by omega)) (ih (i+1) (by omega)) ?_ u
    intro t
    rfl

theorem Projectable.let {p : Program Op A B} {w : Wiring I A}
    {q : Program Op (I.sum B) O} (hp : Projectable location p) (hq : Projectable location q) :
    Projectable location (.let p w q) := by
  let a := expose (p.graph.filterMapAnnotations location)
    (Dataflow.Program.Orders.filterMap location p.graph p.orders)
  let b := expose (q.graph.filterMapAnnotations location)
    (Dataflow.Program.Orders.filterMap location q.graph q.orders)
  exact build_let (p := a.1) (q := b.1) (w := w.get) (d := a.2) (e := b.2) hp hq

theorem Projectable.ret {w : Wiring I O} : Projectable (Op := Op) location (.ret w) := by
  intro s
  rfl

variable {S X Y : Shape}

/-- Expanding a scan preserves projectability for every iteration count. -/
theorem Projectable.scan {p : Program Op (S.sum X) (S.sum Y)}
    (hp : Projectable location p) (n : Nat) : Projectable location (.scan n p) := by
  intro s
  let e := expose (p.graph.filterMapAnnotations location)
    (Dataflow.Program.Orders.filterMap location p.graph p.orders)
  exact scan_build e.1 e.2 hp n n 0 (by simp) s

/-- Sharing the same inputs across a batch needs no additional placement. -/
theorem Projectable.mapWith {p : Program Op (S.sum X) Y}
    (hp : Projectable location p) (n : Nat) : Projectable location (p.mapWith n) := by
  apply Projectable.let
  · exact Projectable.scan (Projectable.let hp Projectable.ret) n
  exact Projectable.let Projectable.ret Projectable.ret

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

/-- The complete plan, including delivery of the outputs. -/
def deliveryPlan (p : Program Op I O) (location : Nat → Option L)
    (eval : ∀ {n}, Op n → (Fin n → V) → V) (test : V → Bool)
    (src : I.Pos → L) (dst : O.Pos → L) (x : I.Pos → V) :=
  letI := O.order
  plan (interpret @eval) test (p.graph.filterMapAnnotations location) src x (some dst)
    (Dataflow.Program.Orders.filterMap location p.graph p.orders)

/-- All crossings of a single placed computation occur on its boundary. -/
theorem deliveryPlan_annotate (p : Program Op I O) {tag : Nat} {l : L}
    (placed : location tag = some l) (src : I.Pos → L) (dst : O.Pos → L) (x : I.Pos → V) :
    (.annotate tag p : Program Op I O).deliveryPlan location @eval test src dst x =
      @deliveries _ _ _ _ I.order src (fun _ => l) x ++
      @deliveries _ _ _ _ O.order (fun _ => l) dst (p.run @eval test x) := by
  have h := route_annotate (location := location) (eval := @eval) (test := test) p tag src x
  unfold route at h
  unfold deliveryPlan plan
  simp only [h, placed, Dataflow.Program.run_filterMapAnnotations, run_graph, run_annotate]

/-- An interrupted pair of endpoints delivers precisely the allowed prefix
of the program's plan, including any output messages. -/
theorem delivered_prefix {p : Program Op I O}
    {src : I.Pos → L} {dst : O.Pos → L} {net : Network (Instruction Op GatesOnly) src dst}
    (built : p.project? location src dst = some net) (x : I.Pos → V)
    (allow : Delivery L V → Bool) :
    let t := p.deliveryPlan location @eval test src dst x
    (executePrefix (Dataflow.Projection.start net (interpret @eval) test x)
      (t.map Delivery.src) allow).1 = t.takeWhile allow := by
  letI := O.order
  unfold project? at built
  exact Dataflow.project_delivered (interpret @eval) test built x allow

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
