module

public import constructions.FlockTyped.LincheckResult
public import security.Proofs.Rendezvous
public import security.Proofs.Structured

/-! The projected peers follow Core's delivery plan, including when
a field-element delivery is refused. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Linear
open Verity Verity.Dataflow Verity.Dataflow.Projection Endpoint Arithmetic
open Verity.Circuit (Shape)
variable (n : Nat)

variable {E : Type} [Zero E] [Add E] [Mul E]
local instance : Numbering ((Tables 64).sum Scalar).Pos := ((Tables 64).sum Scalar).order

def deliveries (x : (Inputs n).Pos → E) :=
  let p := rounds n
  plan fieldOp (fun _ => false) (p.graph.filterMapAnnotations some)
    (source n) x (some target) (Dataflow.Program.Orders.filterMap some p.graph p.orders)

variable {net : Network (Instruction Gate GatesOnly) (source n) target}
  (built : projected n = some net)
include built

theorem interrupted (x : (Inputs n).Pos → E) (allow : Delivery Nat E → Bool) :
    let peers := Projection.start net fieldOp (fun _ => false) x
    let trace := deliveries n x
    (executePrefix peers (trace.map Delivery.src) allow).1 = trace.takeWhile allow := by
  unfold projected Verity.Circuit.Program.project? at built
  exact project_delivered fieldOp (fun _ => false) built x allow

theorem completed (c z : Nat → E) (claim : E) (r : Fin n → E) (who : Nat) :
    let x := input n c z claim r
    let result := Sum.elim (tables 64 (lincheckFold n r c) (lincheckFold n r z))
      (scalar (lincheckRounds r claim (lincheckMessages n r c z)))
    Follows who (Projection.start net fieldOp (fun _ => false) x who)
      (deliveries n x) (localValues target result who) := by
  have h := (rounds n).project_correct some fieldOp (fun _ => false) built (input n c z claim r) who
  rw [run_graph, rounds_eq] at h
  exact h

end Constructions.FlockTyped.Linear
