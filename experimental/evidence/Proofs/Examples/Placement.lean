module

public import evidence.Examples.Rounds.Dataflow
public import evidence.Foundations
public import security.Proofs.Rendezvous
meta import evidence.Examples.Rounds.Dataflow
meta import verity.runtime.Endpoint

@[expose] public section
set_option autoImplicit false
namespace Rounds.Examples.Placement
open Verity Verity.Dataflow Site

variable {V : Type}

set_option maxRecDepth 4096 in
set_option maxHeartbeats 1000000 in
theorem deliveries (commit : V → V) (issue respond : V → V → V) (x r : V) :
    trial commit issue respond x r =
      let c := commit x
      let s := issue r c
      let t := respond x s
      ([(worker,c), (service,s), (worker,t)], some t) := by
  dsimp only [trial]
  erw [runPair_eq]
  · with_unfolding_all rfl
  · with_unfolding_all rfl
  · change ∀ e ∈ [(⟨worker,service,commit x⟩ : Endpoint.Delivery Site V),
        ⟨service,worker,issue r (commit x)⟩,
        ⟨worker,service,respond x (issue r (commit x))⟩], _
    simp only [List.mem_cons,List.not_mem_nil,or_false]
    rintro e (rfl|rfl|rfl) <;> simp

def add? (x y : Option Nat) : Option Nat := do return (← x) + (← y)

/-- The worker owns x. The service owns r and adds it to the commitment.
    If its private input is absent, only the commitment reaches its peer. -/
theorem private_challenge (x : Nat) (r : Option Nat)
    {net : Projection.Network Op source (fun _ : Unit => service)}
    (h : project? source (fun _ => service) exchange = some net) :
    let p := Projection.start net (eval id add? add?) (fun _ => false)
      (Sum.elim (fun _ => some x) (fun _ => r))
    (Endpoint.executePrefix p [worker,service,worker] (fun e => e.value.isSome)).1 =
      match r with
      | none => [⟨worker,service,some x⟩]
      | some c => [⟨worker,service,some x⟩,⟨service,worker,some (c+x)⟩,
          ⟨worker,service,some (x+(c+x))⟩] := by
  have delivered := project_delivered (eval id add? add?) (fun _ => false) h
    (Sum.elim (fun _ => some x) (fun _ => r)) (fun e => e.value.isSome)
  cases r <;> exact delivered

/-- An unavailable private challenge leaves the worker exactly where it
    would be if a service with the challenge had yet to send it. -/
theorem waiting_worker (x c : Nat)
    {net : Projection.Network Op source (fun _ : Unit => service)}
    (h : project? source (fun _ => service) exchange = some net) :
    let p := fun r => Projection.start net (eval id add? add?) (fun _ => false)
      (Sum.elim (fun _ => some x) (fun _ => r))
    let allowed := fun e : Endpoint.Delivery Site (Option Nat) => e.value.isSome
    (Endpoint.executePrefix (p none) [worker,service,worker] allowed).2 worker =
      (Endpoint.executePrefix (p (some c)) [worker] allowed).2 worker := by
  intro p allowed
  let first : List (Endpoint.Delivery Site (Option Nat)) := [⟨worker,service,some x⟩]
  have paused : (Endpoint.executePrefix (p (some c)) [worker] allowed).1 = first := by
    apply (project_prefix_iff (eval id add? add?) (fun _ => false) h
      (Sum.elim (fun _ => some x) (fun _ => some c)) first allowed).mpr
    refine ⟨by simp [first,allowed],fun _ => List.IsPrefix.filter _ ?_⟩
    exact List.prefix_append first [⟨service,worker,some (c+x)⟩,⟨worker,service,some (x+(c+x))⟩]
  have initial : p none worker = p (some c) worker := by
    unfold p Projection.start
    congr 1
    funext ⟨i,own⟩
    cases i <;> first | rfl | cases own
  exact Endpoint.same_state (Prod.ext (private_challenge x none h) rfl)
    (Prod.ext paused rfl) initial rfl

-- The two programs start separately. Only the service can read its challenge.
private def attempt (x r : Option Nat) (senders : List Site) :
    Option (List (Site × Option Nat) × Bool) := do
  let some net := project? source (fun _ => service) exchange | none
  let start : ∀ l, Endpoint Site (Option Nat) (Projection.Here (fun _ : Unit => service) l → Option Nat)
    | worker => Projection.startAt net worker (eval id add? add?) (fun _ => false) (fun _ => x)
    | service => Projection.startAt net service (eval id add? add?) (fun _ => false) (fun _ => r)
  let (sent,rest) := Endpoint.executePrefix start senders (fun e => e.value.isSome)
  let done := match rest worker, rest service with
    | .done _, .done _ => true
    | _, _ => false
  return (sent.map (fun e => (e.src,e.value)),done)

#guard attempt none (some 5) [worker,service,worker] == some ([],false)
#guard attempt (some 2) none [worker,service,worker] == some ([(worker,some 2)],false)
#guard attempt (some 2) (some 5) [worker,worker,service] == some ([(worker,some 2)],false)
#guard attempt (some 2) (some 5) [worker,service,worker] ==
  some ([(worker,some 2),(service,some 7),(worker,some 9)],true)

def partialInputs (b : Bool) : Site → Endpoint Site (Option Message) Unit
  | service => .send worker (some [b]) (.send worker none (.done ()))
  | worker => .recv service fun _ => .recv service fun _ => .done ()

/-- Both reference turns are skipped. The direct executions deliver
    different first arguments before delivering the missing second one. -/
theorem skip_loses_information :
    ¬ Verity.Determines (fun b : Bool => Execution.view "worker"
        [.turn 0 "worker" ([some [b],none].mapM id) none])
      (fun b => Endpoint.history worker
        (Endpoint.executePrefix (A := fun _ => Unit) (partialInputs b) [service,service]).1) := by
  intro h
  have bad := h (u := true) (v := false) (by rfl)
  change [some (some [true]),some none] = [some (some [false]),some none] at bad
  contradiction

namespace Completion

/-- The sender has no inputs. Its peer either accepts the message or
    stops. The scheduler tries exactly the same delivery in both cases. -/
def start (ready : Bool) : Site → Endpoint Site Bool Unit
  | worker => .send service true (.done ())
  | service => if ready then .recv worker (fun _ => .done ()) else .done ()

def run (ready : Bool) :=
  Endpoint.executePrefix (A := fun _ => Unit) (start ready) [worker]

def incoming (ready : Bool) :=
  (run ready).1.filter (fun e => decide (e.dst = worker))

/-- Send completion is observable progress. A blocked sender gets no
    timeout or negative acknowledgement. Incoming payloads alone do
    not determine the sender's state at every prefix. -/
theorem incoming_insufficient :
    ¬ Verity.Determines incoming (fun w => (run w).2 worker) := by
  intro h
  have bad := h (u := true) (v := false) (by rfl)
  change (Endpoint.done () : Endpoint Site Bool Unit) =
    .send service true (.done ()) at bad
  contradiction

end Completion

namespace Annotations
open Foundations Foundations.Example
open Verity.Dataflow.CircuitIndex (Basis)

/-- Both payloads happen to be strings. Their meaning is fixed by the
    constructor, including when a call and a location have the same name. -/
inductive Tag
  | name (s : String)
  | location (p : Party)

def names : Tag → Option String
  | .name s => some s
  | _ => none

def locations : Tag → Option Party
  | .location p => some p
  | _ => none

def product (p : Party) : Program (Basis Verity.Program.BitOp) Tag (Row ⊕ Matrix) Row :=
  matmul.filterMapAnnotations (some ∘ Tag.name)
    |> Program.annotate (.name "prover")
    |> Program.annotate (.location p)

theorem calls_preserved (p : Party) :
    (product p).filterMapAnnotations names = named "prover" matmul := rfl

theorem placement_preserved (p : Party) : (product p).filterMapAnnotations locations =
    place p (matmul.filterMapAnnotations fun _ => none) := rfl

example : (project? (fun _ => "prover") (fun _ => "verifier")
    ((product "verifier").filterMapAnnotations locations)).isSome = true := by rfl

end Annotations

end Rounds.Examples.Placement
