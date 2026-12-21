import security.Proofs.Accounting.Receiver
import security.Proofs.Training.Joint

/- The learning problem is one use of the enforced set. No other
   declaration, attribution of work or sampling experiment is supplied. -/
set_option autoImplicit false
namespace Verity.Learning
open Accounting Matrix Party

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

variable {a b : L} {space : L → Nat} {rate : L → L → Nat}
    (child : Child) (t : Trial d → (system child).order.Tape Obs)
    (m : Trial d → (system child).order.Messages)

local notation "one" => (fun w : Trial d => Protocol.verify (system child) (register (Prod.fst w),())
  (Schedule.visible verifier (Protocol.order (system child)) (m w)) = true)

/-- One matrix period. Only physical hypotheses and authentic reports
    connect the messages to the actual circuit. The child can be either
    checked construction, or any other implementation of the relation. -/
theorem from_verdict
    (sound : proves child)
    (store : ∀ w, one w → (system child).order.sent (attester 0)
      ((system child).sends (attester 0) ((),Store.inputs w.1 w.1 (attester 0)))
      (t w) ((system child).order.visible (attester 0) (m w)))
    (net : ∀ w, one w → (system child).order.sent (attester 1)
      ((system child).sends (attester 1) ((),()))
      (t w) ((system child).order.visible (attester 1) (m w)))
    (fits : ∀ w, one w → (run w).Fits space rate)
    (cut : Mediated devices rate a b)
    (tap : ∀ w, one w → sees (run w) (trace w) a b ticks.lower (Period.messages (t w)).network)
    (duration : ticks.upper = ticks.lower + 32)
    (produced : ∀ w, one w → let msg := Period.messages (m w)
                read (C.values (p.block devices ticks) (trace w)) = Store.answers (Net := Net) (msg.storage,msg.bandwidth))
    (legal : ∀ w, one w → (run w).Legal)
    (memory : ∀ w, one w → ((run w).resident devices ticks.lower).length ≤ s)
    (layout : Pebbling.explained devices ticks run trace one grid side)
    (maxOps allowed required refusals : Nat)
    (reliable : hits (trials d) (fun w => ¬one w) ≤ refusals)
    (margin : 4*allowed < 2^d)
    (gap : let B := limit maxOps (remaining p devices ticks run trace) s h
           (2^B * 2^f * 2^24) * 2^d + refusals < required) :
    ¬forbidden p devices ticks eval x bypass model maxOps allowed required := by
  apply excludes p devices ticks eval x run read bypass model side (E := one) _ duration legal memory layout
    maxOps allowed required refusals reliable margin gap
  intro w hw
  exact ⟨_,enforces devices ticks (run w) read w.1 (trace w) child sound (t w) (m w)
    (store w hw) (net w hw) (fits w hw) cut (tap w hw) duration (produced w hw) hw⟩

end Verity.Learning
