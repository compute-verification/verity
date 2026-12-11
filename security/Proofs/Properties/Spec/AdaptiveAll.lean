module

public import Proofs.Properties.Spec.AdaptiveSound
public import Proofs.Properties.Spec.Weaken
public import Proofs.Properties.Spec.Accepted

/-!
# An adaptive list's soundness from one entry's

A run that ends with bit 1 ends with the verifier's bit of the run itself, so its result is all of what a party besides
the prover holds (`BitLast`). A list on a statement its text gives, made adaptive, is then sound for what its list is sound
for of entry `k`'s run inside (`AdaptiveAllSound`).
-/

@[expose] public section

namespace Core.Spec

open Verity AllSim Properties.Spec.Loop
open scoped ENNReal

theorem shared_inside (L : Log) (k : Nat) : shared ((shared L).inside k) = shared (L.inside k) := by
  apply Array.ext'
  simp only [shared, Log.inside, Array.toList_filter, Array.toList_filterMap]
  induction L.toList with
  | nil => rfl
  | cons e l ih =>
    rcases e with ⟨_ | ⟨j, run⟩, place, sender, receivers, bytes, time⟩
    · by_cases h : (sender != .prover || receivers.any (· != .prover)) = true <;> simp_all
    · by_cases h : (sender != .prover || receivers.any (· != .prover)) = true <;>
        by_cases hj : j = k <;> simp_all

theorem resultOf_shared_inside (L : Log) (k : Nat) : resultOf ((shared L).inside k) = resultOf (L.inside k) := by
  simp only [resultOf, shared_inside]

/-- **A run with bit 1 ends with its bit**: every spec is sound at 0 for its result's log being all of what a party
besides the prover holds of the run. -/
def BitLast : Prop :=
  ∀ (S : Spec) (pp : S.Params) (x : S.Statement) (device : Party → Nat → Capabilities) (fuel : Nat),
    S.SoundFor pp x device fuel (fun run => (resultOf run.log).log = shared run.log) 0

theorem bitLast : BitLast := by
  intro S pp x device fuel
  refine (soundFor_iff S pp x device fuel _ 0).mpr fun P => le_of_eq ?_
  refine prob_gameOf_eq_zero S.parties (fun p given => build S pp p x given) device P (fun run => run.bit = false) _
    (fun run hi h => by simp_all) (fun st turn r run hi h => (AllSim.step_inr_bit h).trans hi) ?_ fuel {} rfl
  intro st turn r run hi h ⟨hb, hn⟩
  rcases AllSim.step_inl_log h with hb' | ⟨place, result, -, -, hlog⟩
  · rw [hb', hi] at hb; cases hb
  apply hn
  rw [hlog, resultOf_push_own, AllSim.shared_push]
  simp

/-- **An adaptive list is sound for one entry's run**: where the list `Spec.all specs`, on the statement `each x` its
text `x` gives, is among the prover and the verifier, keeps the list's id, holds the prover, and is sound at `δ` for `G x` of entry `k`'s run
inside it, the adaptive spec is sound at `δ` for: the verifier's first message reads to a statement `x`, and `G x` holds
of entry `k`'s run inside the list's run up to the list's bit. -/
def AdaptiveAllSound : Prop :=
  ∀ (specs : List Spec) (lid : String) {X : Type} (each : X → (Spec.all specs).Statement) (id : String)
    (most : (Spec.all specs).Params → Nat) (read : ByteArray → Flock.V X) (pp : (Spec.all specs).Params) (k : Nat)
    (G : X → Run → Prop) (δ : ℝ≥0∞), lid = (Spec.all specs).id →
    ((Spec.all specs).parties ++ [Party.prover, .verifier]).eraseDups.length ≤ 2 →
    .prover ∈ (Spec.all specs).parties →
    (∀ x device fuel, (Spec.all specs).SoundFor pp (each x) device fuel (fun run => G x (resultOf (run.log.inside k))) δ) →
    ∀ device fuel, (((Spec.all specs).on lid each).adaptive id most read).SoundFor pp () device fuel
      (fun run => ∃ e, (run.log.of .verifier).message 0 = some e ∧ ∃ x, read e.bytes = .ok x ∧
        G x (resultOf ((resultOf (run.log.inside 1)).log.inside k))) δ

theorem adaptiveAllSound : AdaptiveAllSound := by
  intro specs lid X each id most read pp k G δ hid h2 hp hS device fuel
  subst hid
  refine adaptiveSoundTwo ((Spec.all specs).on (Spec.all specs).id each) id most read pp
    (fun x R => G x (resultOf (R.log.inside k))) δ h2 hp (fun x device fuel => ?_) device fuel
  have h := soundForAnd ((Spec.all specs).on (Spec.all specs).id each) pp x device fuel _ _ δ 0 (hS x device fuel)
    (bitLast ((Spec.all specs).on (Spec.all specs).id each) pp x device fuel)
  rw [add_zero] at h
  refine soundForMono ((Spec.all specs).on (Spec.all specs).id each) pp x device fuel _ _ δ δ (fun run hr => ?_) le_rfl h
  show G x (resultOf ((resultOf run.log).log.inside k))
  rw [hr.2, resultOf_shared_inside]
  exact hr.1

end Core.Spec
