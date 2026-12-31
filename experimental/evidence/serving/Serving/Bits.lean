module

public import verity.circuits.Serialization

/-! Gates on single bits, for the shared circuits that `integrations/program/verity_program/library.py` translates.
    `gates.py` beside it holds the same table. -/
@[expose] public section
set_option autoImplicit false
namespace Verity.Serving

inductive Bits : Nat → Type where
  | const (b : Bool) : Bits 0
  | not : Bits 1
  /-- Of any number of bits. -/
  | and {n : Nat} : Bits n
  | xor {n : Nat} : Bits n

def Bits.code : ∀ {n}, Bits n → Nat
  | _, .const b => b.toNat | _, .not => 2 | _, .and => 3 | _, .xor => 4

def Bits.ofCode (n c : Nat) : Option (Bits n) :=
  match n, c with
  | 0, 0 => some (.const false) | 0, 1 => some (.const true) | 1, 2 => some .not
  | _, 3 => some .and | _, 4 => some .xor | _, _ => none

instance : Circuit.GateCodec Bits where
  id := 1004
  encode := Bits.code
  decode := Bits.ofCode
  decode_encode {n} g := by
    cases g with
    | const b => cases b <;> rfl
    | not => rfl
    | and | xor => rcases n with _ | _ | n <;> rfl

def Bits.eval {n : Nat} (g : Bits n) (x : Fin n → Bool) : Bool :=
  match g with
  | .const b => b
  | .not => !x 0
  | .and => (List.ofFn x).all id
  | .xor => (List.ofFn x).foldl (· != ·) false

end Verity.Serving
