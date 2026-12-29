/-! A codec: an encoding of a block under a seed, a bijection that decoding inverts. A block is one
    word here; a block of k bits is a sequence of words, each encoded under the block's key and its
    position. With it: a toy Sloth for runs. -/
set_option autoImplicit false
namespace Constructions.ForcedReads

structure Codec (Seed Block Enc : Type) where
  encode : Seed → Block → Enc
  decode : Seed → Enc → Block
  decode_encode : ∀ σ B, decode σ (encode σ B) = B
  encode_decode : ∀ σ E, encode σ (decode σ E) = E

namespace Codec
variable {Key Block Enc Challenge Digest : Type} (C : Codec Key Block Enc)

/-- Read the block under its current key σ. Only the digest goes on the wire. -/
def read (H : Challenge → Enc → Digest) (σ : Key) (E : Enc) (s : Challenge) : Block × Digest :=
  (C.decode σ E, H s E)

theorem read_encode (H : Challenge → Enc → Digest) (σ : Key) (B : Block) (s : Challenge) :
    C.read H σ (C.encode σ B) s = (B, H s (C.encode σ B)) :=
  Prod.ext (C.decode_encode σ B) rfl

/-- A new key changes the representation of the same block. -/
def rekey (σ : Key) (E : Enc) (τ : Key) : Enc :=
  C.encode τ (C.decode σ E)

theorem rekey_encode (σ τ : Key) (B : Block) :
    C.rekey σ (C.encode σ B) τ = C.encode τ B := by
  rw [rekey, C.decode_encode]

end Codec

namespace Toy

/-- The toy modulus, a prime that is 3 modulo 4. -/
abbrev p : Nat := 251

/-- Sloth's square root on residues: the even root of x when x is a square, the odd root of -x when not. -/
def root (x : Nat) : Nat :=
  let y := x ^ 63 % p
  if y = 0 then 0 else if (y * y % p == x) == (y % 2 == 0) then y else p - y

/-- Its inverse: one squaring. -/
def square (y : Nat) : Nat := if y % 2 = 0 then y * y % p else (p - y * y % p) % p

set_option maxRecDepth 100000 in
theorem root_lt : ∀ x, x < p → root x < p := by decide

set_option maxRecDepth 100000 in
theorem square_root : ∀ x, x < p → square (root x) = x := by decide

set_option maxRecDepth 100000 in
theorem square_lt : ∀ y, y < p → square y < p := by decide

set_option maxRecDepth 100000 in
theorem root_square : ∀ y, y < p → root (square y) = y := by decide

def iter (f : Nat → Nat) : Nat → Nat → Nat
  | 0, x => x
  | r+1, x => iter f r (f x)

/-- The inverse of `iter f r` when g inverts f. -/
def undo (g : Nat → Nat) : Nat → Nat → Nat
  | 0, x => x
  | r+1, x => g (undo g r x)

theorem iter_root_lt (r : Nat) : ∀ x, x < p → iter root r x < p := by
  induction r with
  | zero => exact fun _ h => h
  | succ r ih => exact fun x h => ih _ (root_lt x h)

theorem undo_iter (r : Nat) : ∀ x, x < p → undo square r (iter root r x) = x := by
  induction r with
  | zero => exact fun _ _ => rfl
  | succ r ih =>
    intro x h
    show square (undo square r (iter root r (root x))) = x
    rw [ih _ (root_lt x h), square_root x h]

theorem undo_square_lt (r : Nat) : ∀ x, x < p → undo square r x < p := by
  induction r with
  | zero => exact fun _ h => h
  | succ r ih => exact fun x h => square_lt _ (ih x h)

theorem iter_undo (r : Nat) : ∀ x, x < p → iter root r (undo square r x) = x := by
  induction r with
  | zero => exact fun _ _ => rfl
  | succ r ih =>
    intro x h
    show iter root r (root (square (undo square r x))) = x
    rw [root_square _ (undo_square_lt r x h), ih x h]

/-- The toy Sloth: the seed masks the block's residue first, then r square roots. The quotient by p is kept. -/
def sloth (r : Nat) : Codec Nat Nat Nat where
  encode σ B := B / p * p + iter root r ((B % p + σ) % p)
  decode σ E := E / p * p + (undo square r (E % p) + p - σ % p) % p
  decode_encode σ B := by
    have lt := iter_root_lt r ((B % p + σ) % p) (Nat.mod_lt _ (by decide))
    have back := undo_iter r ((B % p + σ) % p) (Nat.mod_lt _ (by decide))
    generalize iter root r ((B % p + σ) % p) = a at lt back
    have q : (B / p * p + a) / p = B / p := by unfold p at *; omega
    have m : (B / p * p + a) % p = a := by unfold p at *; omega
    show (B / p * p + a) / p * p + (undo square r ((B / p * p + a) % p) + p - σ % p) % p = B
    rw [q, m, back]
    unfold p; omega
  encode_decode σ E := by
    have lt := undo_square_lt r (E % p) (Nat.mod_lt _ (by decide))
    have back := iter_undo r (E % p) (Nat.mod_lt _ (by decide))
    generalize undo square r (E % p) = u at lt back
    have q : (E / p * p + (u + p - σ % p) % p) / p = E / p := by unfold p at *; omega
    have m : ((E / p * p + (u + p - σ % p) % p) % p + σ) % p = u := by unfold p at *; omega
    show (E / p * p + (u + p - σ % p) % p) / p * p +
      iter root r (((E / p * p + (u + p - σ % p) % p) % p + σ) % p) = E
    rw [q, m, back]
    unfold p; omega

/-- A stand-in for H in runs. It is no hash. -/
def hash (s E : Nat) : Nat := (s + E * 40503 + 1) % 65521

/-- A stand-in for the commitment in runs: binding for salts below 2^16, and not hiding. -/
def commit (B salt : Nat) : Nat := B * 65536 + salt % 65536

end Toy

end Constructions.ForcedReads
