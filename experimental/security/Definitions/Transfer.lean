import security.Definitions.Communication
import security.Definitions.Task
import security.Definitions.Correspondence

/-! The fixed-circuit proofs use these particular hypotheses to bound
`Task.Joint` by reproducing the prover's private answer. -/
set_option autoImplicit false
namespace Verity.Transfer
open Verity Program InputComplexity
variable {W H Z I J A D : Type} {C : CircuitDescription BitOp}

/-! ## What does acceptance establish about the actual circuit?

Here we require exact wire agreement. W includes the task input and any
challenge that changes the computation. H is the verifier's extra randomness.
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

/-! ## How much computation does the check force? -/

/-- Ordinary distributional gate lower bound. No mention of the
prover, its private task, or the ability to remove any of its gates. -/
def ComputationalHardness (ws : List W) (X : W → I → Bool) (T : W → J → Bool)
    (L num den : Nat) :=
  ∀ (E : W → Prop) a, (X ⟶[BitOp.eval,E,a] T) → a < L →
    den * hits ws E ≤ num * ws.length

/-! ## How little communication suffices to generate the values used in the proof? -/

/-- Generate both the original ports and T, preserving the task input.
For each seed one static implementation works across the entire population.
Equality of counts for every test expresses equality in distribution. -/
def InformationalSimplicity (ws : List W) (X : W → I → Bool) (T : W → J → Bool)
    (task : W → A) (xs : List A) (data : A → D → Bool)
    (c k g K : Nat) :=
  ∃ (S : Type) (seeds : List S) (sample : S → A → W),
    0 < (pairs seeds xs).length ∧
    (∀ F : W → Prop, ws.length * hits (pairs seeds xs) (fun p => F (sample p.1 p.2)) =
      (pairs seeds xs).length * hits ws F) ∧
    ∀ s, (∀ x, task (sample s x) = x) ∧
      Low c k data (fun x => Complexity.joint X T (sample s x)) g K

/-! ## Optional hypothesis for the limited-reuse proof -/

/-- A direct-sum inequality on a common event. Split any joint circuit
into one that computes T and one that recovers the entire actual trace
given T. Their combined gate count may exceed the original by at most h.
Neither circuit receives a bit telling it whether E holds. -/
def LimitedReuse (X : W → I → Bool) (T : W → J → Bool) (h : Nat) :=
  ∀ (C : CircuitDescription BitOp) (feed : C.Gate → I) (E : W → Prop),
    let τ := fun w => C.evaluate BitOp.eval (X w ∘ feed)
    Matches E τ T (fun _ => True) (fun _ => True) →
    ∃ a b, a+b ≤ C.computedGates.length+h ∧ (X ⟶[BitOp.eval,E,a] T) ∧
      (Complexity.joint X T ⟶[BitOp.eval,E,b] τ)

end Verity.Transfer
