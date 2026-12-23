module

public import Base.Hash

/-!
# SHA-512 binds, or here is a collision

A construction never assumes SHA-512 collision resistant. It names the strings a run hashes and concludes that what it wants
holds, or that two of those strings, different, have one digest (`Collides`). This file is that conclusion's one definition
and the two ways to use it: `eq_or_collides`, at one digest, and `collisionFree`, the hypothesis the deployed tree's binding
lemmas take of a whole set (`Properties.Certifier.Tree.CF`).
-/

@[expose] public section

namespace Verity.Constructions

/-- **An explicit collision**: a string of `X` and another of `Y` with one SHA-512 digest. -/
def Collides (X Y : ByteArray → Prop) : Prop :=
  ∃ x y, X x ∧ Y y ∧ x ≠ y ∧ Flock.Sha512.hash x = Flock.Sha512.hash y

variable {X X' Y Y' : ByteArray → Prop}

theorem Collides.mono (h : Collides X Y) (hX : ∀ ⦃x⦄, X x → X' x) (hY : ∀ ⦃y⦄, Y y → Y' y) : Collides X' Y' :=
  let ⟨x, y, hx, hy, h⟩ := h
  ⟨x, y, hX hx, hY hy, h⟩

/-- One digest names one string, or the two collide. -/
theorem eq_or_collides {x y : ByteArray} (hx : X x) (hy : Y y) (h : Flock.Sha512.hash x = Flock.Sha512.hash y) :
    x = y ∨ Collides X Y :=
  if e : x = y then .inl e else .inr ⟨x, y, hx, hy, e, h⟩

/-- No collision within `X` is what the deployed tree's binding lemmas ask of `X`. -/
theorem collisionFree (h : ¬ Collides X X) : ∀ x y, X x → X y → Flock.Sha512.hash x = Flock.Sha512.hash y → x = y :=
  fun _ _ hx hy he => (eq_or_collides hx hy he).resolve_right h

end Verity.Constructions
