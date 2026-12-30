module

public import security.Definitions.Models.Training

@[expose] public section

set_option autoImplicit false
namespace Verity.Learning
variable {W Model : Type}

/-- The enwik8 experiment. A checkpoint worth E units of unconstrained
    pre-training compute has a +10% target at 1.1 E, regardless of its cost.
    The sweeps in calibration/learning estimate the largest passing loss in
    millionths of a bit per byte for each start, gain and fit. A missing
    threshold cannot certify a hit. The same circuit must pass each estimate,
    but the seven successful starts may differ. -/
def Enwik8.reaches (starts : Fin 8 → W) (loss : W → Model → Nat)
    (limit : Nat → Fin 10 → W → Option Nat) (gainPct : Nat) (train : W → Model) : Prop :=
  ∀ i : Fin 10, learns (List.finRange 8)
    (fun j model => ∃ threshold, limit gainPct i (starts j) = some threshold ∧
      loss (starts j) model ≤ threshold)
    7 (train ∘ starts)

end Verity.Learning

/-! The enwik8 trial. Fix one Boolean basis, the programs and their input
    wiring before scoring. The caller supplies the numerical implementation,
    faithful MAC annotation, starts and thresholds. No global axiom asserts
    that the task is hard. See calibration/learning for the protocol. -/
namespace Verity.Learning.Enwik8
open Training
variable {Op : Nat → Type} {A W I : Type} {n : Nat}

/-- A indexes precommitted continuation programs, W all allowed inputs.
    Each circuit reads constants and free bits, and returns one fixed-size
    predictor. Each limit is an inclusive micro-bpb threshold at the requested
    gain percentage, or none outside calibration support. -/
structure Study (Op : Nat → Type) (A W I : Type) (n : Nat) where
  eval : ∀ {a}, Op a → (Fin a → Bool) → Bool
  free : W → I → Bool
  code : A → CircuitDescription Op
  feed : ∀ a, (code a).Gate → Bool ⊕ I
  read : ∀ a, Fin n → (code a).Gate
  /-- For each gate implementing a forward projection MAC, its three
      operand words (weight, activation and running sum). Empty elsewhere. -/
  ports : ∀ a, (code a).Gate → Words (code a)
  starts : Fin 8 → W
  loss : W → (Fin n → Bool) → Nat
  limit : Nat → Fin 10 → W → Option Nat

namespace Study
variable (s : Study Op A W I n)

def given (w : W) := withConstants s.free w

def inputs (a : A) (w : W) : (s.code a).Trace := s.given w ∘ s.feed a

def trace (a : A) (w : W) := (s.code a).evaluate s.eval (s.inputs a w)

def train (a : A) (w : W) : Fin n → Bool := s.trace a w ∘ s.read a

def passes (a : A) : Prop := reaches s.starts s.loss s.limit 10 (s.train a)

/-- A successful continuation within the chosen total gate budget.
    Membership is a property of one learner across all starts. -/
def prohibited (limit : Nat) (a : A) : Prop :=
  (s.code a).computedGates.length ≤ limit ∧ s.passes a

/-- Reference projection work. Six layers with twelve square matrices'
    worth of products each, plus one tied output head at width 256.
    Price the 16 forward batches at 12,615 gates per MAC. -/
def referenceGates : Nat := 16 * 64 * 256 * 73 * 256^2 * 12615

def floor : Nat := (referenceGates + 99) / 100
def budget : Nat := 536700000000000

/-- Trial at β = 1/2. Each passing circuit has some collection touching
    at least the floor. Every subset costs at least half its distinct source
    bits to recover at this budget. Reconstruction is exact on all allowed
    inputs, including those outside the eight confirmation starts.

    Scope gap: a learner can update channel gains, normalization parameters
    or the final readout while leaving the projection matrices fixed.
    Changes can reach the MAC inputs, but work outside the annotated MACs
    contributes nothing to the floor. -/
def conjecture : Prop :=
  ∀ a, Hardness s.eval (fun _ => True) s.given (s.code a) (s.inputs a)
    (s.ports a) budget 1 2 floor (s.passes a)

end Study
end Verity.Learning.Enwik8
