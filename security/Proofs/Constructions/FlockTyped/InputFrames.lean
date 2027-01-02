module

public import security.Proofs.Endpoint.Input
public import Proofs.Constructions.FlockTyped.BitCompleteness

public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Phase
open Verity Endpoint Rounds

private theorem request_total (ts : List Move) (ds ms : List Message)
    (nd : ds.length = drawCount ts) (nm : ms.length = sendCount ts) :
    fromInputs prover (request ts ds) ms = some true := by
  induction ts generalizing ds ms with
  | nil =>
    cases ms
    · rfl
    · contradiction
  | cons t ts ih =>
    cases t with
    | draw n =>
      rw [drawCount_draw] at nd
      cases ds with
      | nil => simp at nd
      | cons d ds => rw [request,fromInputs,ite_eq_left rfl]; exact ih ds _ (Nat.succ.inj nd) nm
    | send =>
      rw [sendCount_send] at nm
      cases ms with
      | nil => simp at nm
      | cons m ms => rw [request,fromInputs,ite_eq_left rfl]; exact ih _ ms nd (Nat.succ.inj nm)

theorem input_frames (ts : List Move) (fs : List (Message → Option Message))
    (ds : List Message) (limit : Nat) (bs : Message) (ms : List Message)
    (stable : ∀ f ∈ fs, ∀ m, f m = some [] → Closed f m)
    (nf : fs.length = sendCount ts) (nd : ds.length = drawCount ts) :
    fromInputs prover (requestBits ts (fs.map fun f => receiveFrame f limit []) ds) bs =
      some (some ms) ↔
    bs = ms.flatten ∧ List.Forall₂ (fun f m => f m = some []) fs ms ∧
      ∀ m ∈ ms, m.length ≤ limit := by
  unfold requestBits
  rw [fromInputs_readFrames _ _ _ (fun f m => f m = some [] ∧ m.length ≤ limit) _ _ _
    (total := fun ys hy => request_total ts ds ys nd (hy.trans nf))]
  · rw [← List.forall₂_iff_zip]
    apply and_congr_right
    intro _
    constructor
    · intro paired
      refine ⟨paired.imp (fun _ _ h => h.1),?_⟩
      intro m hm
      obtain ⟨i,rfl⟩ := List.get_of_mem hm
      exact (paired.get (by rw [paired.length_eq]; exact i.isLt) i.isLt).2
    · rintro ⟨paired,fit⟩
      exact List.forall₂_of_length_eq_of_get paired.length_eq fun i hi hj =>
        ⟨paired.get hi hj,fit _ (List.get_mem _ _)⟩
  · intro f hf u m
    rw [receiveFrame,fromInputs_receiveUntil verifier_ne_prover]
    simp only [decide_eq_true_eq]
    exact and_congr_right fun _ => ⟨fun h => ⟨by simpa using (h.2 _ le_rfl).mpr rfl,h.1⟩,
      fun h => ⟨h.2,first_complete (stable f hf) h.1⟩⟩

end Constructions.FlockTyped.Phase
