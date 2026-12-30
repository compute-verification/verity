module

public import constructions.PearlPlus.Instance

/-! `holds_binds` returns its collision as data: `findBreak` of the two openings. Here a leaf hash
    of 2 bits, so that collisions exist: two copies of one opening return no pair, and an opening
    that shows 5 where the other shows 1, both opening the call's root, returns a pair that collides.
    By evaluation, of `findBreak` on the two openings. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.PearlPlus
open Common Verity

/-- The toy scheme's reduction: the two values when their hashes agree, else the two paths. -/
def Toy.breakPair (c : Common.Opened Toy.scheme.opens) : Option (HashCollision Common.Toy.mix) :=
  if h : c.left ≠ c.right ∧ Common.Toy.mix c.left = Common.Toy.mix c.right then some (.mk _ _ h.1 h.2)
  else if h : c.leftOpening ≠ c.rightOpening ∧ Common.Toy.mix c.leftOpening = Common.Toy.mix c.rightOpening then
    some (.mk _ _ h.1 h.2)
  else none

attribute [local irreducible] Common.Toy.mix in
/-- Toward them: both hold of the toy scheme and its hash. -/
theorem Toy.breakCollides : BreakCollides Toy.scheme Common.Toy.mix Toy.breakPair := by
  rintro ⟨⟨_, root, i⟩, v, v', π, π', differ, h, h'⟩
  change (Common.Toy.mix π == root && π[i]? == some (Common.Toy.mix v)) = true at h
  change (Common.Toy.mix π' == root && π'[i]? == some (Common.Toy.mix v')) = true at h'
  simp only [Bool.and_eq_true, beq_iff_eq] at h h'
  unfold Toy.breakPair
  split
  · rfl
  · next no =>
    have ne : π ≠ π' := by
      rintro rfl
      exact no ⟨differ, Option.some.inj (h.2.symm.trans h'.2)⟩
    rw [dite_eq_left_of_eq_true (eq_true ⟨ne, h.1.trans h'.1.symm⟩)]
    rfl

attribute [local irreducible] Common.Toy.mix in
/-- The toy salt's reduction: the coin before each sequence of roots. -/
def Toy.saltPair (coin : Nat) (c : HashCollision (Toy.scheme.salt coin)) : Option (HashCollision Common.Toy.mix) :=
  some ⟨Common.Toy.mix (coin :: c.right), coin :: c.left, coin :: c.right, (), (), fun e => c.differ (List.cons.inj e).2,
    c.same, rfl⟩

theorem Toy.saltCollides : SaltCollides Toy.scheme Common.Toy.mix Toy.saltPair := fun _ _ => rfl

namespace Collide

/-- The toy scheme with a leaf hash of 2 bits: a path is the leaves' hashes modulo 4. -/
def scheme : Scheme := {Toy.scheme with opens := fun _ root i v π => Common.Toy.mix π == root && π[i]? == some (Common.Toy.mix v % 4)}

def leaves : List Nat := [Common.Toy.mix [1] % 4, Common.Toy.mix [2] % 4]
def call : Call := ⟨0, Common.Toy.mix leaves, [2, 2, 1]⟩
def ticket : Ticket := ⟨0, [call]⟩
def roots : List Nat := [Common.Toy.mix leaves]

/-- An opening of tile 0 whose first row of A is `first`. -/
def opening (first : Nat) : TileOpening := ⟨[([first], leaves), ([2], leaves)], [([1], leaves), ([2], leaves)], [], []⟩

/-- **Two copies of one opening return no pair.** -/
theorem same_none : findBreak scheme roots 0 ticket 0 (opening 1) (opening 1) = none := by decide

/-- **Openings that differ return a collision**: both open the call's root at every row, and `findBreak`
    returns the collision of 1 and 5 at row 0. -/
theorem differ_collides :
    opensAll scheme (domainA 0 call) call.rootA [0, 1] (opening 1).a = true ∧
    opensAll scheme (domainA 0 call) call.rootA [0, 1] (opening 5).a = true ∧
    findBreak scheme roots 0 ticket 0 (opening 1) (opening 5) =
      some ⟨(domainA 0 call, call.rootA, 0), [1], [5], leaves, leaves, by decide, by decide +kernel, by decide +kernel⟩ := by
  refine ⟨by decide +kernel, by decide +kernel, by rfl⟩

end Collide
end Constructions.PearlPlus
