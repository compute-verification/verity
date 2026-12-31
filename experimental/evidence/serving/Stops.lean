module

public import evidence.serving.Gates
public import evidence.serving.Decode

/-! One stop position per request, in place of one bit per generated token. -/
@[expose] public section
set_option autoImplicit false
namespace Verity.Serving
open Program

/-- Follow a token back through the circuit: whose it is, and how many were generated up to it.
    `owner` says which request a prompt wire belongs to. -/
def origin {V : Type} (owner : Nat → Option Nat) (h : Seen Op V) : Nat → Nat → Option (Nat × Nat)
  | 0, _ => none
  | fuel+1, i =>
    match h.gates.getD i none with
    | some ⟨_, .eq, a⟩ | some ⟨_, .embed, a⟩ => origin owner h fuel (a 0)
    | some ⟨_, .mlp, a⟩ => origin owner h fuel (a 1)
    | some ⟨_, .sample, a⟩ => (origin owner h fuel (a 0)).map fun (q, n) => (q, n+1)
    | some _ => none
    | none => (owner i).map (·, 0)

/-- The n-th generated token of request q is a stop exactly when n is the supplied position. Zero is none.
    Every other test must already be known. -/
def fromStops (owner : Nat → Option Nat) (stops : List Nat) : Source Op Val Unit := fun h i known _ =>
  match known with
  | some b => some (b, ())
  | none => (origin owner h (h.gates.size + 1) i).map fun (q, n) => (stops[q]? == some n, ())

/-- Bits for a position in 0..n: the least b with n+1 ≤ 2^b. -/
def positionBits (n : Nat) : Nat := if n = 0 then 0 else Nat.log2 n + 1

/-- `limits` gives the most tokens each request can generate. -/
def encodeStops (limits stops : List Nat) : List Bool :=
  (limits.zip stops).flatMap fun (n, s) => (List.range (positionBits n)).map s.testBit

/-- Read one position per request. Refuse a position past the limit and leftover bits. -/
def decodeStops : (limits : List Nat) → List Bool → Option (List Nat)
  | [], a => if a.isEmpty then some [] else none
  | n :: ns, a => do
    let b := positionBits n
    let v := ((a.take b).zipIdx.map fun (t, j) => if t then 2^j else 0).sum
    if a.length < b ∨ n < v then none else return v :: (← decodeStops ns (a.drop b))

end Verity.Serving
