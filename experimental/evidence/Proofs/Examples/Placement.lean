module

public import evidence.Examples.Rounds.Dataflow
public import security.Proofs.Rendezvous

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

end Rounds.Examples.Placement
