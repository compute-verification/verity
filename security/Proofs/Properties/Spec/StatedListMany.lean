module

public import Proofs.Properties.Spec.StatedSoundMany
public import Proofs.Properties.Spec.StatedList

/-!
# A stated list's soundness from one entry's, with any number of parties

Where the list has a party besides the prover and the verifier, a list on a statement its text gives, stated, is sound
for what its list is sound for of entry `k`'s run inside the list's run at place 2 (`StatedListSoundMany`).
-/

@[expose] public section

namespace Core.Spec

open Verity ListSim Properties.Spec.Loop
open scoped ENNReal

/-- **A stated list with a party besides the prover and the verifier is sound for what its list is sound for of entry
`k`'s run**, the list's run being at place 2, on the statement the verifier read. -/
def StatedListSoundMany : Prop :=
  ∀ (specs : List Spec) (lid : String) {X : Type} (each : X → (Spec.list specs).Statement) (id : String)
    (most : (Spec.list specs).Params → Nat) (read : ByteArray → Flock.V X) (pp : (Spec.list specs).Params) (k : Nat)
    (G : X → Run → Prop) (δ : ℝ≥0∞), lid = (Spec.list specs).id →
    2 < ((Spec.list specs).parties ++ [Party.prover, .verifier]).eraseDups.length →
    .prover ∈ (Spec.list specs).parties →
    (∀ x device fuel, (Spec.list specs).SoundFor pp (each x) device fuel (fun run => G x (resultOf (run.log.inside k))) δ) →
    ∀ device fuel, (((Spec.list specs).on lid each).stated id most read).SoundFor pp () device fuel
      (fun run => ∃ e, (run.log.of .verifier).message 0 = some e ∧ ∃ x, read e.bytes = .ok x ∧
        G x (resultOf ((resultOf (run.log.inside 2)).log.inside k))) δ

theorem statedListSoundMany : StatedListSoundMany := by
  intro specs lid X each id most read pp k G δ hid h2 hp hS device fuel
  subst hid
  refine statedSoundMany ((Spec.list specs).on (Spec.list specs).id each) id most read pp
    (fun x R => G x (resultOf (R.log.inside k))) δ h2 hp (fun x device fuel => ?_) device fuel
  have h := soundForAnd ((Spec.list specs).on (Spec.list specs).id each) pp x device fuel _ _ δ 0 (hS x device fuel)
    (bitLast ((Spec.list specs).on (Spec.list specs).id each) pp x device fuel)
  rw [add_zero] at h
  refine soundForMono ((Spec.list specs).on (Spec.list specs).id each) pp x device fuel _ _ δ δ (fun run hr => ?_) le_rfl h
  show G x (resultOf ((resultOf run.log).log.inside k))
  rw [hr.2, resultOf_shared_inside]
  exact hr.1

end Core.Spec
