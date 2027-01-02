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

/-- A placed call sends its inputs to the owner, who keeps the outputs. -/
theorem route_placed {p : Program Op A B} {w : Wiring I A} {q : Program Op (I.sum B) O}
    {k : Nat} {s : I.Pos → L} {x : I.Pos → V} {l : L} (placed : location k = some l) :
    route location @eval test (.let (.annotate k p) w q) s x = do
      let (dst,b) ← q.route location @eval test (Sum.elim s (fun _ => l))
        (Sum.elim x (p.run @eval test (feed w x)))
      return (dst, @deliveries _ _ _ _ A.order (feed w s) (fun _ => l) (feed w x) ++ b) := by
  rw [route_let,route_annotate,placed,run_annotate]
  rfl

/-- An array crossing between distinct owners arrives in index order. -/
theorem deliveries_axis {n : Nat} {a b : L} (h : a ≠ b) (v : Fin n → V) :
    @deliveries L _ _ _ (Shape.axis n).order (fun _ => a) (fun _ => b) v =
      (List.ofFn v).map fun t => (⟨a,b,t⟩ : Delivery L V) := by
  change (List.finRange n).flatMap (fun i => packet a b (v i)) = _
  simp only [packet,ite_eq_right h,← List.map_eq_flatMap,List.finRange,List.map_ofFn]
  rfl

/-- The complete plan, including delivery of the outputs. -/
def deliveryPlan (p : Program Op I O) (location : Nat → Option L)
    (eval : ∀ {n}, Op n → (Fin n → V) → V) (test : V → Bool)
    (src : I.Pos → L) (dst : O.Pos → L) (x : I.Pos → V) :=
  letI := O.order
  plan (interpret @eval) test (p.graph.filterMapAnnotations location) src x (some dst)
    (Dataflow.Program.Orders.filterMap location p.graph p.orders)

/-- If each result already belongs to its recipient, the route is the whole plan. -/
theorem deliveryPlan_of_route {p : Program Op I O} {s : I.Pos → L} {dst : O.Pos → L}
    {x : I.Pos → V} {t : List (Delivery L V)}
    (h : p.route location @eval test s x = some (dst,t)) :
    p.deliveryPlan location @eval test s dst x = t := by
  unfold route at h
  unfold deliveryPlan plan
  simp only [h,deliveries_self,List.append_nil]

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

/-- Running the whole plan leaves every endpoint finished with its own
outputs. In particular no further sends are pending after the last delivery. -/
theorem delivered_all {p : Program Op I O}
    {src : I.Pos → L} {dst : O.Pos → L} {net : Network (Instruction Op GatesOnly) src dst}
    (built : p.project? location src dst = some net) (x : I.Pos → V) :
    let t := p.deliveryPlan location @eval test src dst x
    executePrefix (Dataflow.Projection.start net (interpret @eval) test x) (t.map Delivery.src) =
      (t,fun l => .done (localValues dst (p.run @eval test x) l)) := by
  letI := O.order
  unfold project? at built
  refine executePrefix_iff.mpr ⟨⟨[],by simp,by simp⟩,fun _ _ => rfl,?_⟩
  refine (Dataflow.project_execute_iff (interpret @eval) test built x _ _).mpr ⟨fun _ => rfl,?_⟩
  rw [Dataflow.Program.run_filterMapAnnotations,run_graph]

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

namespace Verity.Dataflow.Projection
open Endpoint
variable {L V S X Y I A B O : Type} [DecidableEq L] {G : Type → Type → Type _}
  {eval : ∀ {J K}, G J K → (J → V) → K → V} {test : V → Bool}

/-- Rewiring a bundle owned at one location preserves that location. -/
theorem constWire {X Y M : Type} (v : M) (f : X → Y) :
    (fun _ => v) ∘ f = fun _ => v := rfl

private theorem describe_let {p : Program G L A B} {q : Program G L (I ⊕ B) O}
    {w : A → I} {d : p.Orders} {e : q.Orders} {s : I → L} {x : I → V}
    {mid : B → L} {dst : O → L} {a b : List (Delivery L V)}
    (hp : describe @eval test p d (s ∘ w) (x ∘ w) = some (mid,a))
    (hq : describe @eval test q e (Sum.elim s mid)
      (Sum.elim x (p.run (m := Id) @eval test (x ∘ w))) = some (dst,b)) :
    describe @eval test (.let p w q) (d,e) s x = some (dst,a ++ b) := by
  erw [describe,hp]
  simp only [Option.bind_eq_bind,Option.bind_some]
  erw [hq]
  rfl

private theorem describe_map (p : Program G L (S ⊕ X) (S ⊕ Y)) (d : p.Orders)
    (same : ∀ v j, p.run (m := Id) @eval test v (.inl j) = v (.inl j))
    (n k i : Nat) (le : i+k ≤ n)
    (s : S → L) (u : S → V) (src : Fin k → X → L) (x : Fin k → X → V)
    (dst : Fin k → Y → L) (log : Fin k → List (Delivery L V))
    (each : ∀ j, describe @eval test p d (Sum.elim s (src j)) (Sum.elim u (x j)) =
      some (Sum.elim s (dst j),log j)) :
    describe @eval test (Program.scanIndexed.go (fun _ : Fin n => p) k i le)
      (orderedScanIndexed.go n p d k i le)
      (Sum.elim s (Function.uncurry src)) (Sum.elim u (Function.uncurry x)) =
      some (Sum.elim s (Function.uncurry dst),(List.finRange k).flatMap log) := by
  induction k generalizing i with
  | zero =>
    simp only [List.finRange_zero,List.flatMap_nil]
    change some (_,[]) = some (_,[])
    congr 2
    funext j
    cases j with
    | inl => rfl
    | inr t => exact Fin.elim0 t.1
  | succ k ih =>
    rw [List.finRange_succ,List.flatMap_cons,List.flatMap_map]
    have tailStep := ih (i+1) (by omega) (src ∘ Fin.succ) (x ∘ Fin.succ)
      (dst ∘ Fin.succ) (log ∘ Fin.succ) (fun j => each j.succ)
    refine describe_let (p := p) (d := d) (mid := Sum.elim s (dst 0)) ?_ ?_
    · refine Eq.trans ?_ (each 0)
      congr 1 <;> funext t <;> cases t <;> rfl
    rw [← List.append_nil ((List.finRange k).flatMap (fun j => log j.succ))]
    refine describe_let (p := Program.scanIndexed.go (fun _ : Fin n => p) k (i+1) (by omega))
      (d := orderedScanIndexed.go n p d k (i+1) (by omega)) (mid := Sum.elim s (Function.uncurry (dst ∘ Fin.succ))) ?_ ?_
    · refine Eq.trans ?_ tailStep
      congr 1 <;> funext t <;> cases t <;> first | rfl | exact same _ _
    erw [describe]
    congr 2
    funext t
    cases t with
    | inl => rfl
    | inr t =>
      rcases t with ⟨j,y⟩
      cases j using Fin.cases <;> rfl

end Verity.Dataflow.Projection
namespace Verity.Circuit.Program
open Dataflow.Projection Endpoint
variable {Op : Nat → Type} [GateCodec Op] {S X Y : Shape} {L V : Type} [DecidableEq L]
  {location : Nat → Option L} {eval : ∀ {n}, Op n → (Fin n → V) → V} {test : V → Bool}

/-- Shared inputs stay at their original owners. Each item contributes
exactly its own deliveries in array order. -/
theorem route_mapWith {p : Program Op (S.sum X) Y} {n : Nat}
    {s : S.Pos → L} {u : S.Pos → V} {src : Fin n → X.Pos → L} {x : Fin n → X.Pos → V}
    {dst : Fin n → Y.Pos → L} {log : Fin n → List (Delivery L V)}
    (each : ∀ j, p.route location @eval test (Sum.elim s (src j)) (Sum.elim u (x j)) =
      some (dst j,log j)) :
    (p.mapWith n).route location @eval test (Sum.elim s (Function.uncurry src))
      (Sum.elim u (Function.uncurry x)) =
        some (Function.uncurry dst,(List.finRange n).flatMap log) := by
  let step : Program Op (S.sum X) (S.sum Y) := .let p
    (.append (.left _ (.id S)) (.right _ (.id X)))
    (.ret (.append (.left _ (.left _ (.id S))) (.right _ (.id Y))))
  let e := expose (step.graph.filterMapAnnotations location)
    (Dataflow.Program.Orders.filterMap location step.graph step.orders)
  have same : ∀ v j, e.1.run (m := Id) (interpret @eval) test v (.inl j) = v (.inl j) := by
    intro v j
    unfold e
    rw [run_expose,Dataflow.Program.run_filterMapAnnotations,run_graph]
    unfold step
    rw [run_let,run_ret]
    simp only [inputs_pair,inputs_left,inputs_id,Sum.elim_inl]
  have head : ∀ j, step.route location @eval test (Sum.elim s (src j)) (Sum.elim u (x j)) =
      some (Sum.elim s (dst j),log j) := by
    intro j
    unfold step
    rw [route_let]
    simp only [Wiring.get_append,Wiring.get_left_eq,Wiring.get_right_eq,Wiring.get_id_eq,
      Function.comp_id,Sum.comp_elim,Sum.elim_comp_inl,Sum.elim_comp_inr,each,route_ret,
      Option.bind_eq_bind,Option.bind_some,List.append_nil]
    rfl
  have whole : (scan n step).route location @eval test
      (Sum.elim s (Function.uncurry src)) (Sum.elim u (Function.uncurry x)) =
      some (Sum.elim s (Function.uncurry dst),(List.finRange n).flatMap log) :=
    describe_map e.1 e.2 same n n 0 (by simp) s u src x dst log head
  unfold mapWith seq
  erw [route_let]
  erw [Wiring.get_id_eq,Function.comp_id,Function.comp_id,whole]
  simp only [route_let,route_ret,Option.bind_eq_bind,Option.bind_some,pure,Pure.pure,List.append_nil]
  simp -index only [Wiring.get_right_eq,Wiring.get_id_eq,Function.comp_id,Sum.elim_comp_inr]
  erw [Option.bind_some,route_ret]
  simp only [Option.bind_some,List.append_nil]
  erw [Wiring.get_right_eq,Wiring.get_id_eq]
  rfl

end Verity.Circuit.Program
