/- A partition of the chosen part of a circuit. One assignment gives
   both stages. The circuit still owns all wires, inputs and outputs. -/
module

@[expose] public section

set_option autoImplicit false
namespace Verity.SPOT
namespace Partition

abbrev Child {B : Type} (children : B → Nat) := (b : B) × Fin (children b)

end Partition

structure Partition (G B : Type) where
  children : B → Nat
  assign : G → Option (Partition.Child children)

namespace Partition
variable {G B : Type} (p : Partition G B)

def child (b : B) (k : Fin (p.children b)) (g : G) := p.assign g = some ⟨b,k⟩
def parent (b : B) (g : G) := ∃ k, p.child b k g

theorem disjoint (b : B) (k l : Fin (p.children b)) (g : G)
    (left : p.child b k g) (right : p.child b l g) : k = l := by
  have eq := Option.some.inj (left.symm.trans right)
  cases eq
  rfl

/-- Group consecutive iterations of a map or scan. Both directions
    are arithmetic on indices, independent of the size of each body. -/
def uniform (count width : Nat) : Partition (Fin (count * width)) (Fin count) where
  children _ := width
  assign i :=
    have pos : 0 < width := Nat.pos_of_ne_zero fun h => by simpa [h] using i.isLt
    some ⟨⟨i.val / width, (Nat.div_lt_iff_lt_mul pos).mpr i.isLt⟩,
      ⟨i.val % width, Nat.mod_lt _ pos⟩⟩

def index {count width : Nat} (b : Fin count) (k : Fin width) : Fin (count * width) :=
  ⟨b.val * width + k.val, Nat.lt_of_lt_of_le
    (by rw [Nat.succ_mul]; omega : b.val * width + k.val < b.val.succ * width)
    (Nat.mul_le_mul_right width b.isLt)⟩

theorem assign_index {count width : Nat} (b : Fin count) (k : Fin width) :
    (uniform count width).child b k (index b k) := by
  have pos : 0 < width := Nat.zero_lt_of_lt k.isLt
  have div : (b.val * width + k.val) / width = b.val := by
    rw [Nat.mul_comm, Nat.mul_add_div pos, Nat.div_eq_of_lt k.isLt, Nat.add_zero]
  simp [child,uniform,index, div,
    Nat.mod_eq_of_lt k.isLt]

end Partition
end Verity.SPOT
