module

public import Flock.Zk

/-! How the verifier holds a number the prover sent. Flock reads it in
    the clear, so it is an element and an equation is tested on the spot.
    Masked Flock reads it behind a committed pad, so it is an affine form in
    the pads and an equation becomes a constraint for the inner proof.
    The sumchecks compute with these operations alone. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Flock.Argument.Verifier
open _root_.Flock

/-- The numbers the sumchecks' messages carry, by their place in the proof. -/
inductive Slot where
  | ab (i : Nat) | c (i : Nat) | zerocheck (round side : Nat) | finalA | finalB | finalC
  | lincheck (round side : Nat) | zPartial (i : Nat)

/-- The three equations of the sumchecks. -/
inductive Tie where
  | cEval | zerocheckFinal | lincheckFinal

/-- Two laws of the field, proved in the Mathlib package. The clear text
    writes some products in another order than the masked one, so
    Flock's equality takes them as hypotheses. -/
def Comm : Prop := ∀ a b : F128, a * b = b * a
def Assoc : Prop := ∀ a b c : F128, a * b * c = a * (b * c)

/-- The arithmetic of a held number. -/
structure Held (A : Type) where
  one : F128 → Slot → A
  /-- 64 numbers sent together -/
  row : Array F128 → (Nat → Slot) → Array A
  add : A → A → A
  /-- a · k -/
  times : A → F128 → A
  shift : A → F128 → A
  /-- Σ wᵢ aᵢ -/
  combine : Array F128 → Array A → A
  /-- the product of the two final values -/
  product : F128 → F128 → A
  /-- an equation: refuse it now, or emit the constraint that it holds -/
  tie : Tie → A → A → V (Array (String × A))

def Tie.refusal : Tie → String
  | .cEval => "zerocheck: CEvalMismatch"
  | .zerocheckFinal => "zerocheck: SumcheckFinalFailed"
  | .lincheckFinal => "lincheck: ConsistencyFailed (sumcheck-final)"

def Tie.constraint : Tie → String
  | .cEval => "zerocheck c_eval"
  | .zerocheckFinal => "zerocheck final a·b"
  | .lincheckFinal => "lincheck final"

@[reducible] def clear : Held F128 where
  one := fun x _ => x
  row := fun xs _ => xs
  add := (· + ·)
  times := (· * ·)
  shift := (· + ·)
  combine := dot
  product := (· * ·)
  tie := fun t x y => if x == y then pure #[] else throw t.refusal

def Slot.pad (lay : _root_.Flock.Zk.PadLayout) : Slot → Nat
  | .ab i => lay.r1ab i
  | .c i => lay.r1c i
  | .zerocheck j t => lay.ml j t
  | .finalA => lay.fa
  | .finalB => lay.fb
  | .finalC => lay.fc
  | .lincheck j t => lay.lc j t
  | .zPartial i => lay.zp i

@[reducible] def behind (lay : _root_.Flock.Zk.PadLayout) : Held _root_.Flock.Zk.Lin where
  one := fun x s => .masked x (s.pad lay) lay.len
  row := fun xs s => (Array.range 64).map fun i => .masked xs[i]! ((s i).pad lay) lay.len
  add := .add
  times := .scale
  shift := .addConst
  combine := fun ws xs => .combo ws xs lay.len
  -- a · b = a'b' + a' h_b + b' h_a + h_ab
  product := fun a b => ⟨a * b,(((Array.replicate lay.len 0).set! lay.fb a).set! lay.fa b).set! lay.hab 1⟩
  tie := fun t x y => pure #[(t.constraint,x.add y)]

end Verity.Flock.Argument.Verifier
