module

public import security.Definitions.Declared
public import security.Definitions.Task
public import security.Definitions.Correspondence

/-! On a draw w = (input x, challenge σ), one circuit can share arbitrary work
    between the declared function f and the target function g using the bits X w.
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

/-- The advantage of computing f and g together over computing f first
    and then g given f is at most Δ gates. Use the same input domain
    throughout. The target function g can return any selected wires, even the full trace. -/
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
