module

public import security.Definitions.Computation
public import verity.circuits.ProgramCode

@[expose] public section

/- One actual circuit C gives a gate trace τ. For a block S of positions,
   write K_F^c(τ|S) for the input length needed to produce the addressed
   bits of S. ΣK (sumK) minimizes total input. N minimizes the number of blocks
   with input cap k. Fix F before choosing C. -/
set_option autoImplicit false
namespace Verity.LocalComplexity
open Program

/-- A maximal run of consecutive values, indexed from gate zero. -/
structure Span where
  start : Nat
  bits : List Bool
  deriving DecidableEq

def encode (part : List Span) : List Bool :=
  part.flatMap fun s => number s.start ++ number s.bits.length ++ s.bits

def positions (part : List Span) : List Nat :=
  part.flatMap fun s => List.range' s.start s.bits.length

/-- The positions of one block are in increasing order. Merge adjacent
    spans within a block. Different blocks may overlap. -/
def valid (τ : List Bool) (part : List Span) : Prop :=
  part.Pairwise (fun a b => a.start + a.bits.length < b.start) ∧
  ∀ s ∈ part, s.bits ≠ [] ∧ τ.extract s.start (s.start + s.bits.length) = s.bits

/-- K_F^c(y) ≤ k. F receives only x. Its output must include any
    addresses needed to locate the values in the trace. -/
def K_le (F : Description) (c : Nat) (y : List Bool) (k : Nat) : Prop :=
  ∃ x : List Bool, x.length ≤ k ∧ ∃ t, F.run x = some t ∧
    t.2.work ≤ c ∧ t.2.sent = y

abbrev Cover := List (List Span × Nat)

/-- Each entry pairs a block's addressed values with its input budget.
    Positions always refer to τ, even for a smaller target. -/
def Covers (F : Description) (c : Nat) (τ : List Bool) (target : List Nat) (parts : Cover) : Prop :=
  target ⊆ parts.flatMap (fun p => positions p.1) ∧
  ∀ p ∈ parts, valid τ p.1 ∧ K_le F c (encode p.1) p.2

def sumK_le (F : Description) (c : Nat) (τ : List Bool) (b : Nat) : Prop :=
  ∃ parts, Covers F c τ (List.range τ.length) parts ∧ (parts.map Prod.snd).sum ≤ b

def N_le_on (F : Description) (c k : Nat) (τ : List Bool) (target : List Nat) (n : Nat) : Prop :=
  ∃ parts, Covers F c τ target parts ∧
    (∀ p ∈ parts, p.2 ≤ k) ∧ parts.length ≤ n

def N_le (F : Description) (c k : Nat) (τ : List Bool) : Nat → Prop :=
  N_le_on F c k τ (List.range τ.length)

open Classical in
/-- The least feasible budget. No feasible budget gives infinity (none). -/
noncomputable def minimum (p : Nat → Prop) : Option Nat :=
  if ∃ b, p b then some (Classical.epsilon fun k => p k ∧ ∀ j, p j → k ≤ j) else none

noncomputable def K (F : Description) (c : Nat) (y : List Bool) :=
  minimum (K_le F c y)

noncomputable def sumK (F : Description) (c : Nat) (τ : List Bool) :=
  minimum (sumK_le F c τ)

noncomputable def N (F : Description) (c k : Nat) (τ : List Bool) :=
  minimum (N_le F c k τ)

end Verity.LocalComplexity
