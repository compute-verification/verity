module

public import evidence.Examples.Rounds.Dataflow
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

/-- A skipped request hides its arguments in reference replay. On direct
    wires the worker already saw the first bit when the second went missing.
    Thus matching a verdict cannot justify replacing the worker's view. -/
theorem skip_loses_information :
    let args := fun b => (#v[some [b], none].get : Fin 2 → Option Message)
    ¬ ∃ recover : Option (List Message) → List (Option (Option Message)), ∀ b,
      recover ((List.ofFn (args b)).mapM id) =
        Endpoint.history worker (Projection.deliveries
          (fun _ => service) (fun _ => worker) (args b)) := by
  rintro args ⟨recover, h⟩
  have ht := h true
  have hf := h false
  change recover none = [some (some [true]), some none] at ht
  change recover none = [some (some [false]), some none] at hf
  have bad := ht.symm.trans hf
  contradiction

end Rounds.Examples.Placement
