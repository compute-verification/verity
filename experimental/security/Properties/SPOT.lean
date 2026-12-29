module

public import verity.protocols.proof.SPOT
public import verity.circuits.Query

@[expose] public section

set_option autoImplicit false
namespace Verity.Properties
open Rounds

/-- Every child gets its statement, in order and with repetitions.
    The base argument must still establish their local correctness. -/
def Encodes {A R B : Type} {n : B → Nat} (s : SPOT.SamplingDesign A R n) (w : A × R)
    (encode : (b : B) → Fin (n b) → Option Message) (statements : List Message) :=
  ∃ xs, s.stageTwo w.1 w.2 = some xs ∧
    xs.map (fun i => encode i.fst i.snd) = statements.map some

/-- The meaning of one base argument request, with optional batching. -/
def Claims (pack : Option Nat) (claim : Message → Prop) (q : Message) : Prop :=
  match pack with
  | none => claim q
  | some width => ∃ ms, SPOT.batch width ms = some q ∧ ∀ m ∈ ms, claim m

variable {Op : Nat → Type} {K : Type} (D : CircuitDescription Op)

/-- In the fixed public context a statement identifies one circuit path
    and the commitment used for each input and output. -/
abbrev Statement (K : Type) := List Nat × (D.Gate → K)

/-- The child argument concerns exactly one circuit with committed inputs
    and outputs. Internal values are witnesses. -/
def Local (eval : ∀ {n}, Op n → Bits n → Bool) (opens : K → Bool → Prop)
    (resolve : Message → Option (Statement D K)) (m : Message) : Prop :=
  ∃ path keys leaf, resolve m = some (path,keys) ∧ D.query path = some leaf ∧
    ∃ t : D.Trace,
      (∀ g ∈ leaf.inputs ++ leaf.outputs, opens (keys g) (t g)) ∧
      ∀ g, leaf.contains g = true → D.correctAt eval t g

/-- The encoder picks the intended child and its commitments. A path's
    advertised outputs need not expose every wire used outside the child,
    so this last check is essential. -/
def Names (resolve : Message → Option (Statement D K)) (m : Message)
    (inside : D.Gate → Prop) (key : D.Gate → K) : Prop :=
  ∃ path keys leaf, resolve m = some (path,keys) ∧ D.query path = some leaf ∧
    (∀ g, leaf.contains g = true ↔ inside g) ∧
    ∀ g, D.boundary inside g → g ∈ leaf.inputs ++ leaf.outputs ∧ keys g = key g

end Verity.Properties
