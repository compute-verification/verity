module

public import verity.circuits.Traversal
public import security.Proofs.Unroll
public import security.Proofs.Index
public import security.Proofs.Projection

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
