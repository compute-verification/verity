module

public import constructions.Common.Merkle

/-! Commitments opened at a position, with a Merkle tree and a toy as instances, and an attester's
    signature. The law of each is completeness: what was committed opens, what was signed verifies.
    Binding and unforgeability are laws of neither: a theorem returns the break. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.Common

/-- A commitment to a sequence of values that opens at a position: `opens root i v path` tests the
    value v at position i. What was committed opens, up to `size` values. A tree in a domain, or under
    a seed, is one commitment for each. -/
structure Positional (V P : Type) where
  size : Nat
  commit : List V → Nat
  path : List V → Nat → P
  opens : Nat → Nat → V → P → Bool
  complete : ∀ vs i v, vs.length ≤ size → vs[i]? = some v → opens (commit vs) i v (path vs i) = true

/-- An attester's signature of a message under its key. -/
structure Signature (K M S : Type) where
  sign : K → M → S
  verify : K → M → S → Bool
  complete : ∀ k m, verify k m (sign k m) = true

namespace Merkle
variable (node : Nat → Nat → Nat)

/-- Pad to a full binary tree. Only the root is sent. -/
def padded {V : Type} (leaf : V → Nat) (blank d : Nat) (vs : List V) :=
  let a := vs.toArray
  (List.range (2^d)).map fun i => (a[i]?.map leaf).getD blank

/-- The single-root specialization of the shared capped tree. -/
def tree {V : Type} (leaf : V → Nat) (blank d : Nat) : Positional V (List Nat) where
  size := 2^d
  commit vs := ((layersUp node d (padded leaf blank d vs)).getLastD []).getD 0 default
  path vs i := siblings (layersUp node d (padded leaf blank d vs)) d i
  opens r i v ss := opensAt node [r] d i (leaf v) ss
  complete vs i v fits at_ := by
    have lt : i < 2^d := Nat.lt_of_lt_of_le (List.getElem?_eq_some_iff.mp at_).1 fits
    let b := padded leaf blank d vs
    have hb : b.length = 2^d := by simp [b,padded]
    have hv : b.getD i default = leaf v := by simp [b,padded,List.getD_eq_getElem?_getD,lt,at_]
    have hc : ∀ cap : List Nat, cap.length = 1 → [cap.getD 0 default] = cap := by
      rintro (_ | ⟨a,_ | t⟩) h <;> simp at h <;> rfl
    have size := cap_length node (Nat.le_refl d) hb
    rw [Nat.sub_self,Nat.pow_zero] at size
    rw [hc _ size,← hv]
    exact opensAt_siblings node (Nat.le_refl d) hb lt

end Merkle

namespace Toy

/-- A toy hash of a sequence of words. It is no hash. -/
def mix (xs : List Nat) : Nat := xs.foldl (fun h x => (h * 1000003 + x + 12345) % 2147483647) 7

/-- Coins for a run by evaluation. -/
def coin (i : Nat) : Nat := 7919 * (i + 1) + 13

/-- A toy commitment: the hash of the values' hashes, and a path is those hashes. -/
def positional (size : Nat) : Positional (List Nat) (List Nat) where
  size := size
  commit vs := mix (vs.map mix)
  path vs _ := vs.map mix
  opens root i v hashes := mix hashes == root && hashes[i]? == some (mix v)
  complete vs i v _ at_ := by simp [at_]

/-- A toy signature: a keyed checksum, which anyone who holds the key verifies. -/
def signature : Signature Nat (List Nat) Nat where
  sign key m := mix (key :: m)
  verify key m sig := sig == mix (key :: m)
  complete _ _ := by simp

/-- Three values under a tree of depth 2. -/
def tree : Positional (List Nat) (List Nat) := Merkle.tree (fun a b => mix [a,b]) mix 0 2

-- A committed value opens at its position, and not at another or as another value.
example : tree.opens (tree.commit [[1],[2],[3]]) 2 [3] (tree.path [[1],[2],[3]] 2) := by decide
example : !tree.opens (tree.commit [[1],[2],[3]]) 1 [3] (tree.path [[1],[2],[3]] 2) := by decide
example : !tree.opens (tree.commit [[1],[2],[3]]) 2 [4] (tree.path [[1],[2],[3]] 2) := by decide

-- A signature is of its message.
#guard !signature.verify 5 [1,2] (signature.sign 5 [1,3])

end Toy
end Constructions.Common
