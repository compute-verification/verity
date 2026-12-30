module

public import constructions.Common.Response

/-! The write challenge selects a bijection for a block B. The encoding E stays
    fixed across reads until a write or a change of key. Only the digest is sent. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.ForcedReads

structure Codec (Key Block Enc : Type) where
  encode : Key → Block → Enc
  decode : Key → Enc → Block
  decode_encode : ∀ σ B, decode σ (encode σ B) = B
  encode_decode : ∀ σ E, encode σ (decode σ E) = E

namespace Codec
variable {Key Block Enc Challenge Digest : Type} (C : Codec Key Block Enc)

/-- A read recovers the block and supplies its current encoding as the response. -/
def forcedRead (key : Key) (E : Enc) : Block × Enc :=
  (C.decode key E, E)

theorem forcedRead_encode (key : Key) (B : Block) :
    C.forcedRead key (C.encode key B) = (B, C.encode key B) :=
  Prod.ext (C.decode_encode key B) rfl

/-- The fresh read challenge enters only at hashing. -/
def respond (H : Challenge → Enc → Digest) (key : Key) (E : Enc) (s : Challenge) : Block × Digest :=
  C.forcedRead key E |> Common.mapResponse (H s)

theorem respond_eq (H : Challenge → Enc → Digest) (key : Key) (E : Enc) (s : Challenge) :
    C.respond H key E s = (C.decode key E, H s E) := rfl

theorem respond_encode (H : Challenge → Enc → Digest) (key : Key) (B : Block) (s : Challenge) :
    C.respond H key (C.encode key B) s = (B, H s (C.encode key B)) := by
  rw [respond, C.forcedRead_encode]
  rfl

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

theorem iter_lt {f : Nat → Nat} (lt : ∀ x, x < p → f x < p) : ∀ r x, x < p → iter f r x < p
  | 0, _, h => h
  | r+1, x, h => iter_lt lt r _ (lt x h)

theorem iter_succ (f : Nat → Nat) : ∀ r x, iter f (r+1) x = f (iter f r x)
  | 0, _ => rfl
  | r+1, x => iter_succ f r (f x)

/-- Iterating the inverse undoes the iteration. -/
theorem iter_undo {f g : Nat → Nat} (lt : ∀ x, x < p → f x < p) (inv : ∀ x, x < p → g (f x) = x) :
    ∀ r x, x < p → iter g r (iter f r x) = x
  | 0, _, _ => rfl
  | r+1, x, h => by rw [iter_succ f,iter,inv _ (iter_lt lt r x h),iter_undo lt inv r x h]

/-- The toy Sloth adds the key to the residue before r square roots. It keeps the quotient by p. -/
def sloth (r : Nat) : Codec Nat Nat Nat where
  encode σ B := B / p * p + iter root r ((B % p + σ) % p)
  decode σ E := E / p * p + (iter square r (E % p) + p - σ % p) % p
  decode_encode σ B := by
    have lt := iter_lt root_lt r ((B % p + σ) % p) (Nat.mod_lt _ (by decide))
    have back := iter_undo root_lt square_root r ((B % p + σ) % p) (Nat.mod_lt _ (by decide))
    generalize iter root r ((B % p + σ) % p) = a at lt back
    have q : (B / p * p + a) / p = B / p := by unfold p at *; omega
    have m : (B / p * p + a) % p = a := by unfold p at *; omega
    show (B / p * p + a) / p * p + (iter square r ((B / p * p + a) % p) + p - σ % p) % p = B
    rw [q, m, back]
    unfold p; omega
  encode_decode σ E := by
    have lt := iter_lt square_lt r (E % p) (Nat.mod_lt _ (by decide))
    have back := iter_undo square_lt root_square r (E % p) (Nat.mod_lt _ (by decide))
    generalize iter square r (E % p) = u at lt back
    have q : (E / p * p + (u + p - σ % p) % p) / p = E / p := by unfold p at *; omega
    have m : ((E / p * p + (u + p - σ % p) % p) % p + σ) % p = u := by unfold p at *; omega
    show (E / p * p + (u + p - σ % p) % p) / p * p +
      iter root r (((E / p * p + (u + p - σ % p) % p) % p + σ) % p) = E
    rw [q, m, back]
    unfold p; omega

/-- The toy Sloth separates keys below p: under two of them a block has two encodings. -/
theorem sloth_separates (r B : Nat) {σ τ : Nat} (lσ : σ < p) (lτ : τ < p) (eq : (sloth r).encode σ B = (sloth r).encode τ B) :
    σ = τ := by
  have lt : ∀ ρ, (B % p + ρ) % p < p := fun ρ => Nat.mod_lt _ (by decide)
  have a := iter_undo root_lt square_root r _ (lt σ)
  have b := iter_undo root_lt square_root r _ (lt τ)
  rw [show iter root r ((B % p + σ) % p) = iter root r ((B % p + τ) % p) from Nat.add_left_cancel eq,b] at a
  unfold p at *; omega

/-- A stand-in for H in runs. It is no hash. -/
def hash (s E : Nat) : Nat := (s + E * 40503 + 1) % 65521

/-- A stand-in for the commitment in runs: binding for salts below 2^16, and not hiding. -/
def commit (B salt : Nat) : Nat := B * 65536 + salt % 65536

end Toy

/-- A codec whose seed enters last: any codec at one fixed seed, then the seed as a mask. -/
def late (c : Codec Nat Nat Nat) : Codec Nat Nat Nat where
  encode σ B := c.encode 0 B ^^^ σ
  decode σ E := c.decode 0 (E ^^^ σ)
  decode_encode σ B := by rw [Nat.xor_assoc,Nat.xor_self,Nat.xor_zero,c.decode_encode]
  encode_decode σ E := by rw [c.encode_decode,Nat.xor_assoc,Nat.xor_self,Nat.xor_zero]

/-- **Why the seed must enter first.** `late` meets the codec's law, yet the work of an encode is on a word
    that does not depend on the key: a prover does it once, holds the one word, and has the block's
    encoding under every key by one mask: a re-key costs it no encode. ONE execution; no assumption. -/
theorem late_shares_work (c : Codec Nat Nat Nat) (B : Nat) : ∃ word, ∀ σ, (late c).encode σ B = word ^^^ σ :=
  ⟨c.encode 0 B,fun _ => rfl⟩

end Constructions.ForcedReads
