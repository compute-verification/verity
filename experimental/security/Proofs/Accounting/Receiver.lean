import security.Proofs.Accounting.Payload
import security.Proofs.Accounting.Residual
import security.Proofs.Accounting.Declared

/- From a pointwise enforced set to restrictions across inputs of one
   placed circuit. The application supplies the task separately. -/
set_option autoImplicit false
namespace Verity.Matrix
open Accounting Security

variable {O : Nat → Type} {C : CircuitDescription O} {L W : Type}
  (p : Placement C L) (devices : L → Prop) (ticks : Std.Rco Nat) (run : W → Pebbling p)
  (τ : W → C.Trace) (data : W → Store.Data) (read : Readout (p.block devices ticks))
  {E : W → Prop}

/-- Observation of the physical receiver, including all the unchecked
    and auxiliary bits. The enforced set does not mention a transcript. -/
def constrained (w : W) : Prop :=
  enforced (Requirements devices ticks (run w) read (data w)) (τ w)

/-- Only the link has a common type. Individual runs may have
    different circuits, placements, readouts and copy schedules. -/
theorem channels {circuit : W → CircuitDescription O}
    (place : ∀ w, Placement (circuit w) L) (devices : L → Prop) (ticks : Std.Rco Nat)
    (copies : ∀ w, Pebbling (place w)) (trace : ∀ w, (circuit w).Trace)
    (data : W → Store.Data) (answer : ∀ w, Readout ((place w).block devices ticks))
    (ok : ∀ w, E w → enforced (Requirements devices ticks (copies w) (answer w) (data w)) (trace w)) :
    let link := fun w => incoming devices ticks.lower (copies w) (trace w)
    possibilities E (words ∘ link) (2^106) ∧
    possibilities E link (2^202) ∧
    ∀ w, E w → answer w ((circuit w).values ((place w).block devices ticks) (trace w)) = Store.selected (data w) := by
  classical
  intro link
  let s : W → Request := fun w => if h : E w then (ok w h).choose
    else ⟨⟨fun _ => false,fun _ => false⟩,0⟩
  have h (w) (hw : E w) : Requirements devices ticks (copies w) (answer w) (data w) (trace w) (s w) := by
    simp only [s,dite_eq_left hw]
    exact (ok w hw).choose_spec
  have matchLink (w) (hw : E w) : link w = stream (s w).declaration := (h w hw).frames
  have value := word_bound s (E := E) fun w hw => (h w hw).tiles
  have entire := stream_bound s data (fun w hw => (h w hw).bound) value
  exact ⟨value.map id (fun w hw => congrArg words (matchLink w hw)),
    entire.map id matchLink,fun w hw => (h w hw).replies⟩

theorem channel (ok : ∀ w, E w → constrained p devices ticks run τ data read w) :
    let link := fun w => incoming devices ticks.lower (run w) (τ w)
    possibilities E (words ∘ link) (2^106) ∧
    possibilities E link (2^202) ∧
    ∀ w, E w → read (C.values (p.block devices ticks) (τ w)) = Store.selected (data w) :=
  channels (circuit := fun _ => C) (fun _ => p) devices ticks run τ data (fun _ => read) ok

/-- All three descriptions cover the same computed bit vector. -/
def limit (operations remaining retained side : Nat) :=
  min (min operations (106 + remaining)) (retained + 202 + side)

/-- The number of actual operations whose values can vary even when
    all sixteen delivered value bytes stay fixed. Includes all runs. -/
noncomputable def remaining :=
  (Accounting.residual C (p.block devices ticks) τ (fun w => words (incoming devices ticks.lower (run w) (τ w)))).length

variable {s h : Nat} (eval : ∀ {i}, O i → Bits i → Bool) (x : W → C.Trace)

local notation "trace" => (fun w => C.evaluate eval (x w))

/-- A task-independent consequence. The 40 memory bits are a required
    readout of this very same record. No independent work credits. -/
theorem receiver_limit
    (ok : ∀ w, E w → constrained p devices ticks run trace data read w)
    (duration : ticks.upper = ticks.lower + 32)
    (legal : ∀ w, E w → (run w).Legal)
    (memory : ∀ w, E w → ((run w).resident devices ticks.lower).length ≤ s)
    (side : W → Bits h)
    (layout : Pebbling.explained devices ticks run trace E
      (fun w => incoming devices ticks.lower (run w) (trace w)) side) :
    let B := limit (C.work (p.block devices ticks) (fun _ => 1)) (remaining p devices ticks run trace) s h
    possibilities E (fun w => C.values (p.block devices ticks) (trace w)) (2^B) ∧
    ∀ w, E w → read (C.values (p.block devices ticks) (trace w)) = Store.selected (data w) := by
  intro B
  obtain ⟨values,frames,reply⟩ := channel p devices ticks run trace data read ok
  have work := residual_bound C (p.block devices ticks) trace _ values
  have inputs : possibilities E (fun w => C.values (p.block devices ticks) (trace w)) (2^(s + 202 + h)) := by
    apply Accounting.block_bound C (p.block devices ticks) eval x _ _ side frames
    apply Pebbling.coverage devices ticks run trace _ side legal memory layout
    intro u v _ _ same t lo hi
    let i : Fin 32 := ⟨t-ticks.lower,by omega⟩
    have eq := congrFun same i
    simpa only [incoming,Pebbling.arrived,show ticks.lower + i.val = t by dsimp [i]; omega] using eq
  exact ⟨((all_values C (p.block devices ticks) trace E).min_bits work).min_bits inputs,reply⟩

section
open Party PoUW
variable {Op : Nat → Type} {C : CircuitDescription Op} {L : Type} {E : W → Prop}
    {n c k r t s h : Nat} (p : Placement C L) (devices : L → Prop) (ticks : Std.Rco Nat)
    (eval : ∀ {i}, Op i → Bits i → Bool) (x : W → C.Trace)
    (D : CircuitDescription Op) (provided : W → D.Trace)
    (reg : D.Gate → Bool) (group : D.Gate → Fin n)
    (ok : D.policy reg group c k = true)
    (prior : possibilities E (fun w => fun i : {g // D.computed g = false ∧ reg g = true} =>
      provided w i.val) (2^r))
    (credit : List D.Gate) (ops : ∀ i ∈ credit, D.computed i = true)
    (supply : Matches E (fun w => C.evaluate eval (x w)) (fun w => D.evaluate eval (provided w))
      (p.block devices ticks) (· ∈ credit))
    (different : DistinctOn E (fun w => D.evaluate eval (provided w)) credit)

variable {space : L → Nat} {rate : L → L → Nat} {a b : L}
    (run : W → Pebbling p) (data : W → Store.Data) (child : Child)
    (tape : W → Fin t → (system child).order.Tape Obs)
    (m : W → Fin t → (system child).order.Messages)
    (verified : ∀ w, E w → ∀ i, (system child).verify (register (data w),())
      ((system child).order.visible verifier (m w i)) = true)
    (net : ∀ w, E w → ∀ i, (system child).order.sent (attester 1)
      ((system child).sends (attester 1) ((),())) (tape w i)
      ((system child).order.visible (attester 1) (m w i)))
    (limits : ∀ w, E w → (run w).Fits space rate)
    (cut : Mediated devices rate a b)
    (tap : ∀ w, E w → ∀ i : Fin t, sees (run w) (C.evaluate eval (x w)) a b
      (ticks.lower + 32*i.val) (Period.messages (tape w i)).network)
    (duration : ticks.upper = ticks.lower + 32*t)
    (legal : ∀ w, E w → (run w).Legal)
    (memory : ∀ w, E w → ((run w).resident devices ticks.lower).length ≤ s)
    (extra : W → Bits h)
    (layout : Pebbling.explained devices ticks run (fun w => C.evaluate eval (x w)) E
      (fun w => arrivals devices ticks.lower t (run w) (C.evaluate eval (x w))) extra)

    (period : Fin t)
    (store : ∀ w, E w → (system child).order.sent (attester 0)
      ((system child).sends (attester 0) ((),Store.inputs (data w) (data w) (attester 0)))
      (tape w period) ((system child).order.visible (attester 0) (m w period)))
    (answers : ({g // p.block devices ticks g} → Bool) → Fin 5 → Bits 8)
    (produced : ∀ w, E w → let msgs := Period.messages (m w period)
      answers (C.values (p.block devices ticks) (C.evaluate eval (x w))) =
        Store.answers (Net := Net) (msgs.storage,msgs.bandwidth))

/-- Available information in the common record. The bound from counting
    every operation once still applies if the policy itself is loose. -/
def budget (operations credits registered k n retained periods other : Nat) :=
  min (min operations (operations - credits + (registered + k*n)))
    (retained + (32 + 192*periods) + other)

include ok prior ops supply different verified net limits cut tap duration legal memory layout store produced in
/-- Three bounds on exactly the same actual block. D is a policy
    witness linked by supply. It need not equal the wire encoding in
    the matrix frames. No learning task is involved. -/
theorem joint_bound :
    possibilities E (fun w => C.values (p.block devices ticks) (C.evaluate eval (x w)))
      (2^(budget (C.work (p.block devices ticks) (fun _ => 1)) credit.length r k n s t h)) ∧
    ∀ w, E w → answers (C.values (p.block devices ticks) (C.evaluate eval (x w))) =
      Store.selected (data w) := by
  have workCap := matched_bound p devices ticks eval x D provided reg group ok prior credit ops supply different
  have plain := all_values C (p.block devices ticks) (fun w => C.evaluate eval (x w)) E
  have linkCap := period_bound p devices ticks eval x run child _
    (generated_registration E data) tape m net verified limits cut tap duration
    legal memory extra layout
  refine ⟨(plain.min_bits workCap).min_bits linkCap,?_⟩
  intro w hw
  have inspected := Matrix.memory child (register (data w)) (Store.inputs (data w) (data w) (attester 0))
    (tape w period) (m w period) (store w hw) (verified w hw period)
  exact (produced w hw).trans (Store.selected_eq (Net := Net) (data w) _ _ inspected).1

end

end Verity.Matrix
