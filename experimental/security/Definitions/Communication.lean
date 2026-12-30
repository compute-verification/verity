module

public import security.Definitions.Complexity
public import security.Definitions.InputComplexity

/-! Static communication. Count incoming wires once per receiving block.
Primary inputs known before the draw may be supplied as literals.
A block need not be contiguous. Fixed input and output selection is free.
The bounds use Core's four cost coordinates. This is a circuit partition,
not a claim about what a fixed interpreter can do with framed messages. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer
open Verity Program InputComplexity
variable {W I J O : Type} {c k g K : Nat}

abbrev Block (C : CircuitDescription BitOp) := List C.Gate × List C.Gate

/-- A baseline input is a primary bit replaceable by a fixed literal
on the whole input domain. In particular any bit of a fixed θ qualifies.
Agreement on a successful subset alone is insufficient. -/
def Baseline (C : CircuitDescription BitOp) (X : W → I → Bool)
    (feed : C.Gate → I) (j : C.Gate) :=
  C.computed j = false ∧ ∀ x y, X x (feed j) = X y (feed j)

/-- An input list may overcount a block's distinct incoming wires. -/
def Blocks (C : CircuitDescription BitOp) (bs : List (Block C)) (c k K : Nat)
    (X : W → I → Bool) (feed : C.Gate → I) :=
  (bs.flatMap Prod.fst).Perm C.computedGates ∧
  (bs.map (fun b => b.2.length)).sum ≤ K ∧
  ∀ b ∈ bs, b.1.length ≤ c ∧ b.2.length ≤ k ∧
    ∀ i ∈ b.1, ∀ j ∈ C.sources i, j ∈ b.1 ∨ j ∈ b.2 ∨ Baseline C X feed j

/-- Circuits with fixed blocks, closed under wiring outputs to inputs.
The second circuit pays for each import, including those from the first.
A free output can only select an existing wire. -/
inductive Low (c k : Nat) : {I J : Type} → (W → I → Bool) → (W → J → Bool) →
    Nat → Nat → Prop where
  | circuit {I J : Type} {X : W → I → Bool} {Y : W → J → Bool} {g K : Nat}
      (C : CircuitDescription BitOp) (bs : List (Block C))
      (work : C.computedGates.length ≤ g) (feed : C.Gate → I)
      (blocks : Blocks C bs c k K X feed) (read : J → C.Gate)
      (eq : ∀ w, C.evaluate BitOp.eval (X w ∘ feed) ∘ read = Y w) : Low c k X Y g K
  | seq {I J O : Type} {X : W → I → Bool} {Y : W → J → Bool} {Z : W → O → Bool}
      {g K u v : Nat} (first : Low c k X Y g K) (second : Low c k Y Z u v) :
      Low c k X Z (g+u) (K+v)

variable {X : W → I → Bool} {Y : W → J → Bool}

/-- Comm(f; cTot) ≤ kTot under the two local caps in b. The inputs X
    specify the available bits, including any baseline constants. -/
def Comm (X : W → I → Bool) (f : W → J → Bool) (b : Cost) : Prop :=
  ∃ g K, g ≤ b.cTot ∧ K ≤ b.kTot ∧ Low b.cLoc b.kLoc X f g K

end Verity.Transfer
