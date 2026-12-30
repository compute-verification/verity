module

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

/-- The level above a level of the tree. -/
def up (f : Nat → Nat) (i : Nat) : Nat := node (f (2 * i)) (f (2 * i + 1))

/-- The root of the 2^d leaves f. -/
def root : Nat → (Nat → Nat) → Nat
  | 0, f => f 0
  | d+1, f => root d (up node f)

/-- The siblings of leaf i and of each node above it. -/
def path : Nat → (Nat → Nat) → Nat → List Nat
  | 0, _, _ => []
  | d+1, f, i => f (if i % 2 = 0 then i + 1 else i - 1) :: path d (up node f) (i / 2)

/-- The root a leaf and its siblings give at position i. -/
def climb : Nat → Nat → List Nat → Nat
  | _, x, [] => x
  | i, x, s :: ss => climb (i / 2) (if i % 2 = 0 then node x s else node s x) ss

theorem length_path : ∀ (d : Nat) (f : Nat → Nat) (i : Nat), (path node d f i).length = d
  | 0, _, _ => rfl
  | d+1, f, i => by rw [path,List.length_cons,length_path d]

theorem climb_path : ∀ (d : Nat) (f : Nat → Nat) (i : Nat), i < 2^d →
    climb node i (f i) (path node d f i) = root node d f
  | 0, f, i, lt => by
    obtain rfl : i = 0 := by simpa using lt
    rfl
  | d+1, f, i, lt => by
    have above : (if i % 2 = 0 then node (f i) (f (if i % 2 = 0 then i + 1 else i - 1))
        else node (f (if i % 2 = 0 then i + 1 else i - 1)) (f i)) = up node f (i / 2) := by
      unfold up
      rcases Nat.mod_two_eq_zero_or_one i with e | e
      · rw [ite_eq_left e,ite_eq_left e,show 2 * (i / 2) = i by omega]
      · rw [ite_eq_right (by omega),ite_eq_right (by omega),show 2 * (i / 2) = i - 1 by omega,show i - 1 + 1 = i by omega]
    rw [path,climb,above,climb_path d (up node f) (i / 2) (by rw [Nat.pow_succ] at lt; omega)]
    rfl

/-- **The Merkle tree of depth d**, with a hash of a leaf's value and one of a node's two children; a
    place with no value holds the leaf `blank`. -/
def tree {V : Type} (leaf : V → Nat) (blank d : Nat) : Positional V (List Nat) where
  size := 2^d
  commit vs := root node d fun i => (vs[i]?.map leaf).getD blank
  path vs i := path node d (fun i => (vs[i]?.map leaf).getD blank) i
  opens r i v ss := decide (i < 2^d) && ss.length == d && climb node i (leaf v) ss == r
  complete vs i v fits at_ := by
    have lt : i < 2^d := Nat.lt_of_lt_of_le (List.getElem?_eq_some_iff.mp at_).1 fits
    have := climb_path node d (fun i => (vs[i]?.map leaf).getD blank) i lt
    simp only [at_,Option.map_some,Option.getD_some] at this
    simp [lt,length_path,this]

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
#guard tree.opens (tree.commit [[1],[2],[3]]) 2 [3] (tree.path [[1],[2],[3]] 2)
#guard !tree.opens (tree.commit [[1],[2],[3]]) 1 [3] (tree.path [[1],[2],[3]] 2)
#guard !tree.opens (tree.commit [[1],[2],[3]]) 2 [4] (tree.path [[1],[2],[3]] 2)

-- A signature is of its message.
#guard !signature.verify 5 [1,2] (signature.sign 5 [1,3])

end Toy
end Constructions.Common
