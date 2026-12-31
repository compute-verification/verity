module

public import security.Definitions.Communication

/-! Properties of one declared function on a fixed input layout.
    The circuit, its input wires and readout are fixed across draws. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer
open Verity Program
variable {W I J : Type}

namespace FixedGates
variable {A V R : Type}

/-- A data bit or a literal, with the challenge supplied separately. -/
def data (u : A → V → Bool) (x : A) := Sum.elim (u x) (id : Bool → Bool)

def inputs (u : A → V → Bool) (coins : R → I → Bool) (w : A × R) :=
  Sum.elim (data u w.1) (coins w.2)

end FixedGates

def trace (C : CircuitDescription BitOp) (feed : C.Gate → I) (X : W → I → Bool) (w : W) :=
  C.evaluate BitOp.eval (X w ∘ feed)

/-! ## Circuit complexity -/

/-- Size(f) ≤ c given inputs X. A single NAND circuit must agree with f
    throughout E. It receives no indication of whether the draw is in E. -/
abbrev Size (X : W → I → Bool) (f : W → J → Bool) (c : Nat)
    (E : W → Prop := fun _ => True) : Prop :=
  X ⟶[BitOp.eval,E,c] f

/-- The minimum is attained. An impossible function has no minimum. -/
structure MinSize {W I J : Type} (X : W → I → Bool) (f : W → J → Bool)
    (n : Nat) (E : W → Prop := fun _ => True) : Prop where
  fits : Size X f n E
  least : ∀ a, Size X f a E → n ≤ a

/-- Any circuit smaller than L agrees with f on at most num/den of the draws. -/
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

/-- These four conditions imply `Tests`. Each test on products of distinct pairs of bits uses at
most five coordinates. No assumption about independence of the outputs. -/
structure Probes (X : W → I → Bool) (T : W → J → Bool) (E : W → Prop)
    (pulse : J → W → Prop := fun _ _ => True) : Prop
    where
  raw : ∀ i a, (∃ w, E w ∧ pulse i w ∧ X w a = false) → ∃ w, E w ∧ X w a = false ∧ T w i = false
  dark : ∀ i j k, ∃ w, E w ∧ T w i = false ∧ T w j = false ∧ T w k = false
  light : ∀ i j k l, ∃ w, E w ∧ pulse i w ∧ T w i = true ∧ (j = i ∨ T w j = false) ∧
    (k = i ∨ T w k = false) ∧ (l = i ∨ T w l = false)
  high : ∀ i j u, (∃ w, E w ∧ X w u = true) →
    ∃ w, E w ∧ T w i = false ∧ T w j = false ∧ X w u = true

end Parents

end Verity.Transfer
