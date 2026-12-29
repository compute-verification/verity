module

public import constructions.PearlPlus.Sound

/-! `holds_binds` returns its collision as data: `findBreak` of the two openings. Here a leaf hash
    of 2 bits, so that collisions exist: two copies of one opening return no pair, and an opening
    that shows 5 where the other shows 1, both opening the call's root, returns a pair that collides.
    By evaluation, of `findBreak` on the two openings. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.PearlPlus.Collide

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

end Constructions.PearlPlus.Collide
