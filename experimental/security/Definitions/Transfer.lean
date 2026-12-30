module

public import security.Definitions.Communication
public import security.Definitions.Task
public import security.Definitions.Correspondence

/-! Work over functions of a draw w, typically (workload x, challenge σ).
    X w lists available input bits. The declared function f and the target function g (selected
    actual outputs) can be computed jointly, with arbitrary sharing.
    Size and Comm state upper bounds so a nonexistent circuit never costs zero. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer
open Verity Program InputComplexity
variable {W H Z I J A D : Type} {C : CircuitDescription BitOp}

/-! ## Correctness

W includes the task input and any challenge that changes the computation.
H is the verifier's extra randomness.
Z is the portion seen by the circuit, including answers to ideal queries. -/

def trace (C : CircuitDescription BitOp) (feed : C.Gate → I) (X : W → I → Bool) (w : W) :=
  C.evaluate BitOp.eval (X w ∘ feed)

/-- The visible tape has the same law at every input. -/
abbrev IndependentView (hs : List H) (view : W → H → Z) : Prop :=
  ∃ ref : H → Z, ∀ w (B : Z → Prop),
    hits hs (fun h => B (view w h)) = hits hs (fun h => B (ref h))

/-- Bound acceptance outside E on the original experiment. E may refer
to a fixed wiring or to the wiring selected by a dynamic program. -/
abbrev AcceptedOutside (ws : List W) (hs : List H) (accept : W → H → Prop)
    (view : W → H → Z) (E : Z → W → Prop) (err scale : Nat) : Prop :=
  scale * hits (pairs ws hs) (fun p => accept p.1 p.2 ∧ ¬ E (view p.1 p.2) p.1)
    ≤ err * (pairs ws hs).length

/-- T is the ordered vector of forced functions on W. The same wire
must supply each coordinate throughout E z, once the tape z is fixed.
The tape has the same law at every w. Error is measured on the original
experiment, with no independence of error and private success required. -/
structure Correspondence (ws : List W) (hs : List H)
    (accept : W → H → Prop) (view : W → H → Z) (E : Z → W → Prop)
    (tr : Z → W → C.Trace) (T : W → J → Bool) (err scale : Nat) : Prop where
  matched : ∀ z, Matches (E z) (tr z) T (fun _ => True) (fun _ => True)
  independent : IndependentView hs view
  error : AcceptedOutside ws hs accept view E err scale

/-! ## Circuit complexity -/

/-- Size(f) ≤ c given inputs X. A single NAND circuit must agree with f
    throughout E. It receives no indication of whether the draw is in E. -/
abbrev Size (X : W → I → Bool) (f : W → J → Bool) (c : Nat)
    (E : W → Prop := fun _ => True) : Prop :=
  X ⟶[BitOp.eval,E,c] f

/-- Ordinary distributional gate lower bound. No mention of the
prover, its private task, or the ability to remove any of its gates. -/
def SizeLowerBound (ws : List W) (X : W → I → Bool) (f : W → J → Bool)
    (L num den : Nat) :=
  ∀ (E : W → Prop) a, Size X f a E → a < L →
    den * hits ws E ≤ num * ws.length

open Classical in
/-- Count each distinct computed source of the indicated values once. -/
noncomputable def used (C : CircuitDescription BitOp) (pin : J → C.Gate) : List C.Gate :=
  C.computedGates.filter fun g => decide (∃ j, pin j = g)

/-- A stronger lower bound on T. Count only the computed gates that
    directly supply coordinates of T in each implementation. -/
def SourceBound (ws : List W) (X : W → I → Bool) (T : W → J → Bool)
    (L num den : Nat) :=
  ∀ (E : W → Prop) (C : CircuitDescription BitOp) (feed : C.Gate → I) (pin : J → C.Gate),
    (∀ w, E w → trace C feed X w ∘ pin = T w) → (used C pin).length < L →
    den * hits ws E ≤ num * ws.length

/-- On any j distinct coordinates up to depth, each bit pattern has
    probability at most factor / 2^j. A factor of one gives uniform
    marginals. The distribution may be arbitrary on larger sets. -/
def PatternBound {V : Type} (ws : List W) (u : W → V → Bool) (depth factor : Nat) :=
  ∀ l : List V, l.Nodup → l.length ≤ depth → ∀ F : W → Prop,
    (∀ v ∈ l, ∀ w z, F w → F z → u w v = u z v) →
    2^l.length * hits ws F ≤ factor * ws.length

namespace Parents

/-- No output is a primary input. Any two outputs can vanish together.
Each output can be high while any two other outputs are low.
The high witness for i can be restricted to a pulse, a subset of
runs chosen separately for i. Every input low on that witness can
also be low when output i is low. The default allows every run. -/
structure Tests (X : W → I → Bool) (T : W → J → Bool) (E : W → Prop)
    (pulse : J → W → Prop := fun _ _ => True) : Prop where
  different : ∀ i a, ∃ w, E w ∧ T w i ≠ X w a
  off : ∀ i j, ∃ w, E w ∧ T w i = false ∧ T w j = false
  isolate : ∀ i j k, ∃ w, E w ∧ pulse i w ∧ T w i = true ∧
    (j = i ∨ T w j = false) ∧ (k = i ∨ T w k = false)
  raw : ∀ i a, (∃ w, E w ∧ pulse i w ∧ X w a = false) → ∃ w, E w ∧ X w a = false ∧ T w i = false

/-- Each of these tests on products of distinct pairs of bits uses at
most five coordinates. No assumption about independence of the outputs. -/
structure Probes (X : W → I → Bool) (T : W → J → Bool) (E : W → Prop)
    (pulse : J → W → Prop := fun _ _ => True) : Prop
    extends Tests X T E pulse where
  dark : ∀ i j k, ∃ w, E w ∧ T w i = false ∧ T w j = false ∧ T w k = false
  light : ∀ i j k l, ∃ w, E w ∧ pulse i w ∧ T w i = true ∧ (j = i ∨ T w j = false) ∧
    (k = i ∨ T w k = false) ∧ (l = i ∨ T w l = false)
  high : ∀ i j u, (∃ w, E w ∧ X w u = true) →
    ∃ w, E w ∧ T w i = false ∧ T w j = false ∧ X w u = true

end Parents

/-- The advantage of computing f and g together over computing f first
    and then g given f is at most Δ gates. Use the same input domain
    throughout. The actual function g may include f or even a full trace. -/
def LimitedReuse (X : W → I → Bool) (f : W → J → Bool) (Δ : Nat) : Prop :=
  ∀ ⦃K : Type⦄ ⦃g : W → K → Bool⦄ ⦃E : W → Prop⦄ ⦃c : Nat⦄,
    Size X (Complexity.joint f g) c E →
    ∃ a b, a+b ≤ c+Δ ∧ Size X f a E ∧ Size (Complexity.joint X f) g b E

/-! ## Communication complexity -/

/-- One comparison circuit works on the whole event E. It only receives data,
    so it need not be able to decide E. -/
def CommOn (data : A → D → Bool) (b : Cost) (E : A → Prop) (values : A → J → Bool) :=
  ∃ answer, Comm data answer b ∧ ∀ x, E x → answer x = values x

/-- Preserve the task input and the full law of the draw. Each independent
    seed selects one circuit. Only agreement on E is required of its output.
    The same property applies to declared values and to actual wires. -/
def DistributionalComm (ws : List W) (task : W → A) (xs : List A)
    (data : A → D → Bool) (b : Cost) (E : W → Prop) (values : W → J → Bool) :=
  ∃ (S : Type) (seeds : List S) (sample : S → A → W),
    0 < (pairs seeds xs).length ∧
    (∀ F : W → Prop, ws.length * hits (pairs seeds xs) (fun p => F (sample p.1 p.2)) =
      (pairs seeds xs).length * hits ws F) ∧
    ∀ s, (∀ x, task (sample s x) = x) ∧
      CommOn data b (E ∘ sample s) (values ∘ sample s)

end Verity.Transfer
