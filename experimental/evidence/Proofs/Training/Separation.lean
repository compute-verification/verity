module

public import evidence.Proofs.Accounting.Receiver
public import evidence.Proofs.Training.Joint

@[expose] public section

/- The learning problem is one use of the enforced set. No other
   declaration, attribution of work or sampling experiment is supplied. -/
set_option autoImplicit false
namespace Verity.Learning
open Accounting Matrix

variable {O : Nat → Type} {C : CircuitDescription O} {L : Type}
  {d s h f : Nat} (p : Placement C L) (devices : L → Prop) (ticks : Std.Rco Nat)
  (eval : ∀ {i}, O i → Bits i → Bool) (x : Trial d → C.Trace)
  (run : Trial d → Pebbling p) (read : Readout (p.block devices ticks))
  (bypass : Trial d → Bits f)
  (model : Store.Data → (({g // p.block devices ticks g} → Bool) × Bits f) → Bits d → Bool)
  (side : Trial d → Bits h)

local notation "trace" => (fun w => C.evaluate eval (x w))
local notation "grid" => (fun w => incoming devices ticks.lower (run w) (trace w))
local notation "output" => (fun w : Trial d => model (Prod.fst w) (C.values (p.block devices ticks) (trace w),bypass w))

/-- A capability bound on any subpopulation satisfying the constraints.
    No protocol, prover, verifier or reference implementation occurs here. -/
theorem under_constraints {E : Trial d → Prop}
    (ok : ∀ w, E w → constrained p devices ticks run trace Prod.fst read w)
    (duration : ticks.upper = ticks.lower + 32)
    (legal : ∀ w, E w → (run w).Legal)
    (memory : ∀ w, E w → ((run w).resident devices ticks.lower).length ≤ s)
    (layout : Pebbling.explained devices ticks run trace E grid side) :
    let B := limit (C.work (p.block devices ticks) (fun _ => 1)) (remaining p devices ticks run trace) s h
    hits (trials d) (fun w => E w ∧ learned w.2 (output w)) ≤
      (2^B * 2^f * 2^24) * 2^d := by
  intro B
  obtain ⟨cap,bytes⟩ := receiver_limit p devices ticks run Prod.fst read eval x ok duration legal memory side layout
  exact five (cap.pair (bits E bypass)) (read ∘ Prod.fst) bytes model

/-- The frequency threshold concerns *all* datasets. An implementation
    cannot hide arbitrarily many successes in runs outside the constraints. -/
theorem excludes {E : Trial d → Prop}
    (ok : ∀ w, E w → constrained p devices ticks run trace Prod.fst read w)
    (duration : ticks.upper = ticks.lower + 32)
    (legal : ∀ w, E w → (run w).Legal)
    (memory : ∀ w, E w → ((run w).resident devices ticks.lower).length ≤ s)
    (layout : Pebbling.explained devices ticks run trace E grid side)
    (maxOps allowed required exceptions : Nat)
    (outside : hits (trials d) (fun w => ¬E w) ≤ exceptions)
    (margin : 4*allowed < 2^d)
    (gap : let B := limit maxOps (remaining p devices ticks run trace) s h
           (2^B * 2^f * 2^24) * 2^d + exceptions < required) :
    ¬forbidden p devices ticks eval x bypass model maxOps allowed required := by
  refine rule_out p devices ticks eval x bypass model E read
    (fun g => limit g (remaining p devices ticks run trace) s h) (by unfold limit; intros; omega)
    (receiver_limit p devices ticks run Prod.fst read eval x ok duration legal memory side layout)
    (δ := 0) ?_ maxOps allowed required exceptions outside margin ?_
  · simp [hits]
  · simpa using gap

end Verity.Learning
