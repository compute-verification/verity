/-! A Merkle tree over any digest, of 2^d leaves, and its law: a leaf and its path climb to the root. -/
set_option autoImplicit false
namespace Constructions.FlockTyped

namespace Tree
variable {D : Type} (node : D → D → D)

/-- The level above a level of the tree. -/
def up (f : Nat → D) (i : Nat) : D := node (f (2 * i)) (f (2 * i + 1))

/-- The root of the 2^d leaves f. -/
def root : Nat → (Nat → D) → D
  | 0, f => f 0
  | d + 1, f => root d (up node f)

/-- The siblings of leaf i and of each node above it. -/
def path : Nat → (Nat → D) → Nat → List D
  | 0, _, _ => []
  | d + 1, f, i => f (if i % 2 = 0 then i + 1 else i - 1) :: path d (up node f) (i / 2)

/-- The root a leaf and its siblings give at position i. -/
def climb : Nat → D → List D → D
  | _, x, [] => x
  | i, x, s :: ss => climb (i / 2) (if i % 2 = 0 then node x s else node s x) ss


theorem length_path : ∀ (d : Nat) (f : Nat → D) (i : Nat), (path node d f i).length = d
  | 0, _, _ => rfl
  | d + 1, f, i => by rw [path, List.length_cons, length_path d]

/-- **A leaf and its path climb to the root.** -/
theorem climb_path : ∀ (d : Nat) (f : Nat → D) (i : Nat), i < 2 ^ d → climb node i (f i) (path node d f i) = root node d f
  | 0, f, i, lt => by
    obtain rfl : i = 0 := by simpa using lt
    rfl
  | d + 1, f, i, lt => by
    have above : (if i % 2 = 0 then node (f i) (f (if i % 2 = 0 then i + 1 else i - 1))
        else node (f (if i % 2 = 0 then i + 1 else i - 1)) (f i)) = up node f (i / 2) := by
      unfold up
      rcases Nat.mod_two_eq_zero_or_one i with e | e
      · rw [ite_eq_left e, ite_eq_left e, show 2 * (i / 2) = i by omega]
      · rw [ite_eq_right (by omega), ite_eq_right (by omega), show 2 * (i / 2) = i - 1 by omega, show i - 1 + 1 = i by omega]
    rw [path, climb, above, climb_path d (up node f) (i / 2) (by rw [Nat.pow_succ] at lt; omega)]
    rfl

end Tree

end Constructions.FlockTyped
