module

public import evidence.serving.Serve
public import evidence.serving.Decode

/-! One stop position per request, in place of one bit per generated token. -/
@[expose] public section
set_option autoImplicit false
namespace Verity.Serving
open Program
variable {c : Config}

/-- Follow a token back through the circuit: whose it is, and how many were generated up to it. -/
def origin {V : Type} (h : Seen Op V) : Nat → Nat → Option (Fin (c.q+1) × Nat)
  | 0, _ => none
  | fuel+1, i =>
    match h.gates.getD i none with
    | some ⟨_, .eos, a⟩ | some ⟨_, .embed, a⟩ => origin h fuel (a 0)
    | some ⟨_, .mlp, a⟩ => origin h fuel (a 1)
    | some ⟨_, .sample, a⟩ => (origin h fuel (a 0)).map fun (q, n) => (q, n+1)
    | some _ => none
    | none =>
      if initial : i < Dataflow.Numbering.size (Input c) then
        match (Dataflow.Numbering.name ⟨i, initial⟩ : Input c) with
        | .prompt q _ => some (q, 0)
        | _ => none
      else none

/-- The n-th generated token of request q is a stop exactly when n is the supplied position. Zero is none.
    Every other test must already be known. -/
def fromStops (stop : Fin (c.q+1) → Nat) : Source Op Val Unit := fun h i known _ =>
  match known with
  | some b => some (b, ())
  | none => (origin (c := c) h (h.gates.size + 1) i).map fun (q, n) => (stop q == n, ())

/-- Bits for a position in 0..n: the least b with n+1 ≤ 2^b. -/
def positionBits (n : Nat) : Nat := if n = 0 then 0 else Nat.log2 n + 1

def encodeStops (n stop : Fin (c.q+1) → Nat) : List Bool :=
  (List.finRange _).flatMap fun q => (List.range (positionBits (n q))).map fun j => (stop q).testBit j

/-- Read one position per request. Refuse a position past the limit and leftover bits. -/
def decodeStops (n : Fin (c.q+1) → Nat) (a : List Bool) : Option (Fin (c.q+1) → Nat) :=
  let go := (List.finRange (c.q+1)).foldlM (m := Option) (init := (a, ([] : List Nat))) fun (a, out) q =>
    let b := positionBits (n q)
    let v := ((a.take b).zipIdx.map fun (t, j) => if t then 2^j else 0).sum
    if a.length < b ∨ n q < v then none else some (a.drop b, out ++ [v])
  match go with
  | some ([], out) => some fun q => out.getD q.val 0
  | _ => none

end Verity.Serving
