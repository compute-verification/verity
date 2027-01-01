module

public import evidence.Proofs.Examples.Separation
public import evidence.Proofs.Training.Adaptive

@[expose] public section
set_option autoImplicit false
namespace Verity.Example.Port
open Learning Matrix Accounting

/-- Recover the concrete receiver entirely from its frame stream. -/
theorem frame_determination (u v : Bits 256)
    (same : incoming receivers 0 transfer (trace u) = incoming receivers 0 transfer (trace v)) :
    circuit.values (placed.block receivers window) (trace u) = circuit.values (placed.block receivers window) (trace v) := by
  apply circuit.determines (placed.block receivers window) identityBit (fun w g => w (index g))
    (E := fun _ : Bits 256 => True)
    (record := fun w => incoming receivers 0 transfer (trace w)) _ u v trivial trivial same
  intro g cross x y _ _ eq
  rcases transfer.boundary receivers window legal g cross with kept | ⟨t,_,hi,arrived⟩ | fresh
  · simp [Pebbling.resident,transfer] at kept
  · have payload := congrFun eq ⟨t,hi⟩
    simp only [incoming,Pebbling.arrived,Nat.zero_add] at payload
    exact List.map_inj_left.mp payload g arrived
  · exact (no_local_input g fresh).elim

/-- Re-derive the bound without using the original receiver theorem. -/
theorem same_bound (send : Trial 184 → Bits 256)
    (model : Store.Data → Record → Bits 184 → Bool) (E : Trial 184 → Prop)
    (ok : ∀ w, E w → constrained placed receivers window (fun _ => transfer) (fun w => trace (send w))
      Prod.fst replies w) :
    2^22 * hits (trials 184) (fun w => E w ∧
      learned w.2 (model w.1 (circuit.values (placed.block receivers window) (trace (send w))))) ≤
      (trials 184).length := by
  let received := fun w => incoming receivers 0 transfer (trace (send w))
  let blockValues := fun w => circuit.values (placed.block receivers window) (trace (send w))
  have identified : Verity.Determines received blockValues := fun _ _ => frame_determination _ _
  obtain ⟨recover,eq⟩ := identified.factor
  let aux := fun w => (transfer.stored receivers 0 (trace (send w)),fun _ : Fin 32 => ())
  have single : possibilities E aux 1 :=
    ⟨[([],fun _ => ())],Nat.le_refl _,fun _ _ => List.mem_singleton.mpr rfl⟩
  have determined := local_observations (C := fun _ => circuit) (p := fun _ => placed)
    receivers 0 (fun _ => transfer) (fun w => trace (send w)) (fun _ _ => ()) received
    (fun _ _ arrived _ => ([],arrived)) (E := E) (fun _ _ _ => rfl)
    (replies ∘ recover) (fun store => model store ∘ recover)
    (reply := fun w => replies (blockValues w)) (predict := fun w => model w.1 (blockValues w))
    (fun w _ => congrArg replies (eq w)) (fun w _ => congrArg (model w.1) (eq w))
  have cap := adaptive (C := fun _ => circuit) (fun _ => placed) receivers window
    (fun _ => transfer) (fun w => trace (send w)) (fun _ => replies) ok aux single
    (fun w => model w.1 (blockValues w)) determined
  apply Nat.le_trans (Nat.mul_le_mul_left _ cap)
  rw [trial_size]
  decide

#print axioms same_bound
end Verity.Example.Port
