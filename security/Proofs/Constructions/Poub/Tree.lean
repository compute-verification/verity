import Poub.P2
import Proofs.Constructions.Merkle

/-!
# PoUS's tree binds: two accepted paths to one index, or a SHA-512 collision

`P2.Registration.checkPath` checks a block on PoUS's root with `PousVerifier.Merkle.verifyPath` over `packageLeaf`.
`store_bind`: two blocks with accepted paths at one index under one root are one block, or two of the strings the two
checks hash (`pathHashed`: the row, the leaf, each node) are an explicit SHA-512 collision. Leaves and nodes are separated
by their first byte, `0x00` and `0x01`.
-/

set_option autoImplicit false

namespace Verity.Constructions.Poub

open PousVerifier.Merkle Properties.Certifier.Bytes Merkle

local instance : LawfulBEq ByteArray where
  eq_of_beq h := ByteArray.ext (beq_iff_eq.1 h)
  rfl {a} := by show (a.data == a.data) = true; exact beq_self_eq_true _

/-- What `rowDigest` hashes for a block. -/
def rowInput (b : ByteArray) : ByteArray := Flock.HmRow.rowPrefixV2 (8 * b.size) ++ b

/-- What `packageLeaf` hashes for block `j` of a registration. -/
def leafInput (reg : _root_.Poub.P2.Registration) (j : Nat) (b : ByteArray) : ByteArray :=
  ByteArray.mk #[0] ++ reg.salt ++ le (j / reg.blocksPerSegment) 8 ++ le (j % reg.blocksPerSegment) 2 ++ rowDigest b

/-- **The strings `checkPath j b path` hashes**: the block's row, its leaf, and each node its path climbs. -/
def pathHashed (reg : _root_.Poub.P2.Registration) (j : Nat) (b : ByteArray) (path : Array ByteArray) (y : ByteArray) :
    Prop :=
  y = rowInput b ∨ y = leafInput reg j b ∨
    climbHashed j (reg.blocks - 1) (Flock.Sha512.hash (leafInput reg j b)) path.toList y

/-- **PoUS's tree binds**: two blocks with accepted paths at one index of the registered root are one, or the strings
the two checks hash hold an explicit SHA-512 collision. -/
theorem store_bind {reg : _root_.Poub.P2.Registration} {j : Nat} {b b' : ByteArray} {path path' : Array ByteArray}
    (h : reg.checkPath j b path = true) (h' : reg.checkPath j b' path' = true) :
    b = b' ∨ Collides (pathHashed reg j b path) (pathHashed reg j b' path') := by
  unfold _root_.Poub.P2.Registration.checkPath at h h'
  rw [verifyPath_eq] at h h'
  simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at h h'
  obtain ⟨hs, -, hc⟩ := h
  obtain ⟨hs', -, hc'⟩ := h'
  rcases climb_bind _ _ _ _ (Flock.Sha512.hash (leafInput reg j b)) (Flock.Sha512.hash (leafInput reg j b'))
    (hash_size _) (hash_size _) hc hc' with e | b0
  rotate_left
  · exact .inr (b0.mono (fun _ => (.inr <| .inr ·)) fun _ => (.inr <| .inr ·))
  rcases eq_or_collides (X := pathHashed reg j b path) (Y := pathHashed reg j b' path') (.inr (.inl rfl))
    (.inr (.inl rfl)) e with e | b0
  rotate_left; · exact .inr b0
  have e := (append_inj e rfl).2
  rcases eq_or_collides (X := pathHashed reg j b path) (Y := pathHashed reg j b' path') (.inl rfl) (.inl rfl) e
    with e | b0
  rotate_left; · exact .inr b0
  exact .inl (append_inj e (by rw [hs, hs'])).2

end Verity.Constructions.Poub
