module

public import evidence.Proofs.Accounting.Payload
public import security.Proofs.Accounting.Residual
public import security.Proofs.Accounting.Declared

@[expose] public section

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
  ∃ d, Requirements devices ticks (run w) read (data w) (τ w) d

/-- Only the link has a common type. Individual runs may have
    different circuits, placements, readouts and copy schedules. -/
theorem channels {circuit : W → CircuitDescription O}
    (place : ∀ w, Placement (circuit w) L) (devices : L → Prop) (ticks : Std.Rco Nat)
    (copies : ∀ w, Pebbling (place w)) (trace : ∀ w, (circuit w).Trace)
    (data : W → Store.Data) (answer : ∀ w, Readout ((place w).block devices ticks))
    (ok : ∀ w, E w → ∃ d, Requirements devices ticks (copies w) (answer w) (data w) (trace w) d) :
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

/-- Available information in the common record. The bound from counting
    every operation once still applies if the policy itself is loose. -/
def budget (operations credits registered k n retained periods other : Nat) :=
  min (min operations (operations - credits + (registered + k*n)))
    (retained + (32 + 192*periods) + other)

end Verity.Matrix
