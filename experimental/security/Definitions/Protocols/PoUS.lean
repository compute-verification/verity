import security.Definitions.Finite
import verity.protocols.Message

/-! Proof of useful space. A trusted encoder turns the registered values W
    into a public part pp and a code of B blocks of ℓ bits, under an ideal
    primitive ω that setup samples. The encoder sees ω whole and its coins
    are erased; the decoder and the online prover reach ω only by queries.
    The memory attester reads k blocks at indices it draws, one at a time. -/
set_option autoImplicit false
namespace Verity.PoUS

/-- An ideal primitive. Setup samples one ω; online parties query it. -/
structure Primitive where
  Ω : Type
  Query : Type
  Answer : Type
  answer : Ω → Query → Answer

/-- W has n bits and pp has t bits. The code has B blocks of ℓ bits. -/
structure Encoding (M : Primitive) where
  n : Nat
  t : Nat
  B : Nat
  ℓ : Nat
  Coins : Type
  encode : Bits n → M.Ω → Coins → Bits t × (Fin B → Bits ℓ)
  decode : Bits t → (Fin B → Bits ℓ) → (M.Query → M.Answer) → Bits n

namespace Encoding
variable {M : Primitive} (e : Encoding M)

abbrev Code := Fin e.B → Bits e.ℓ

/-- The store is useful: decoding returns W on every setup. -/
def Decodes : Prop :=
  ∀ W ω r, e.decode (e.encode W ω r).1 (e.encode W ω r).2 (M.answer ω) = W

/-- |C| ≥ |W|, and |C| + |pp| ≤ (num/den)·|W|. Then W cannot sit in pp. -/
def Compact (num den : Nat) : Prop :=
  e.n ≤ e.B * e.ℓ ∧ den * (e.B * e.ℓ + e.t) ≤ num * e.n

/-- Any function of W, pp, the code and the whole primitive. Its output is
    the state kept after setup; its length is what PoUS bounds. -/
abbrev Preprocessor := Bits e.n → Bits e.t → e.Code → M.Ω → List Bool

/-- One setup and one audit: the primitive, the encoder's coins, the k indices. -/
abbrev Outcome (k : Nat) := M.Ω × e.Coins × (Fin k → Fin e.B)

end Encoding

/-- Probability at most num/den over the runs, counted with repetition. -/
def atMost {R : Type} (runs : List R) (num den : Nat) (event : R → Prop) : Prop :=
  hits runs event * den ≤ num * runs.length

end Verity.PoUS
