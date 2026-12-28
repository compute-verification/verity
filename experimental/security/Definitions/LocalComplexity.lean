import security.Definitions.Boolean
import security.Definitions.Complexity

/- Local complexity uses one fixed Boolean program across all calls. -/
set_option autoImplicit false
namespace Verity.LocalComplexity
open Program

/-- A maximal run of consecutive values, indexed from gate zero. -/
structure Span where
  start : Nat
  bits : List Bool
  deriving DecidableEq

/-- Self-delimiting base two. Zero ends the word. For n+1, emit the
    low bit of n after a continuation bit and recurse on n / 2. -/
def number : Nat → List Bool
  | 0 => [false]
  | n+1 => true :: (n % 2 == 1) :: number (n / 2)

def encode (part : List Span) : List Bool :=
  part.flatMap fun s => number s.start ++ number s.bits.length ++ s.bits

def positions (part : List Span) : List Nat :=
  part.flatMap fun s => List.range' s.start s.bits.length

/-- The end of each call delimits its list of spans. Adjacent spans
    within one call must be merged. Separate calls may overlap. -/
def valid (τ : List Bool) (part : List Span) : Prop :=
  part.Pairwise (fun a b => a.start + a.bits.length < b.start) ∧
  ∀ s ∈ part, s.bits ≠ [] ∧ τ.extract s.start (s.start + s.bits.length) = s.bits

/-- K ≤ k. A fresh call gets exactly x. No address, call index or
    previous result is supplied alongside it. -/
def K_le (F : Boolean) (c : Nat) (z : List Bool) (k : Nat) : Prop :=
  ∃ x : List Bool, x.length ≤ k ∧ ∃ t, F.run x = some t ∧
    t.2.operations ≤ c ∧ t.2.sent = z

abbrev Cover := List (List Span × Nat)

/-- Each entry pairs a partial trace with its own input budget. All
    addresses refer to τ, even when covering only some of its positions. -/
def Covers (F : Boolean) (c : Nat) (τ : List Bool) (target : List Nat) (parts : Cover) : Prop :=
  target ⊆ parts.flatMap (fun p => positions p.1) ∧
  ∀ p ∈ parts, valid τ p.1 ∧ K_le F c (encode p.1) p.2

def B_le (F : Boolean) (c : Nat) (τ : List Bool) (b : Nat) : Prop :=
  ∃ parts, Covers F c τ (List.range τ.length) parts ∧ (parts.map Prod.snd).sum ≤ b

def N_le_on (F : Boolean) (c k : Nat) (τ : List Bool) (target : List Nat) (n : Nat) : Prop :=
  ∃ parts, Covers F c τ target parts ∧
    (∀ p ∈ parts, p.2 ≤ k) ∧ parts.length ≤ n

def N_le (F : Boolean) (c k : Nat) (τ : List Bool) : Nat → Prop :=
  N_le_on F c k τ (List.range τ.length)

noncomputable def K (F : Boolean) (c : Nat) (z : List Bool) :=
  Complexity.minimum (K_le F c z)

noncomputable def B (F : Boolean) (c : Nat) (τ : List Bool) :=
  Complexity.minimum (B_le F c τ)

noncomputable def N (F : Boolean) (c k : Nat) (τ : List Bool) :=
  Complexity.minimum (N_le F c k τ)

end Verity.LocalComplexity
