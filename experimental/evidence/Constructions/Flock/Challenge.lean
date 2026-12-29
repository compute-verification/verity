import Lean.Elab.Tactic
import evidence.Constructions.Flock.Spot

/-! The first challenge at sixteen blocks: the block its ninth byte names
    (`block`), and the challenge split into that block and its other bits. -/
set_option autoImplicit false

open Lean Elab Tactic in
/-- Unfolds a private definition of an imported module. -/
elab "unfold_private " module:ident name:ident : tactic => do
  evalTactic (← `(tactic| unfold $(mkIdent (mkPrivateNameCore module.getId name.getId))))

namespace Verity.Flock.Argument

/-- The byte string of a message of whole bytes. -/
theorem toBytes_ofFn {n : Nat} (c : Bits n) (whole : n % 8 = 0) : toBytes (List.ofFn c) = some (bytesOfBits c) := by
  have same : ∀ {m k : Nat} (e : m = k) (f : Bits m) (g : Bits k),
      (∀ i (a : i < m) (b : i < k), f ⟨i,a⟩ = g ⟨i,b⟩) → bytesOfBits f = bytesOfBits g := by
    intro m k e f g h
    subst e
    exact congrArg _ (funext fun i => h i.val i.isLt i.isLt)
  simp only [toBytes, List.size_toArray, List.length_ofFn, whole, ↓reduceIte, Option.some.injEq]
  exact same (by simp) _ _ fun i a b => by simp

namespace Challenge

private def nibble (a b c d : Bool) : Fin 16 :=
  ⟨a.toNat + 2*b.toNat + 4*c.toNat + 8*d.toNat,by cases a <;> cases b <;> cases c <;> cases d <;> decide⟩

/-- The block that a first challenge selects among sixteen. -/
def block (c : Bits (8*82)) : Fin 16 := nibble (c ⟨64,by omega⟩) (c ⟨65,by omega⟩) (c ⟨66,by omega⟩) (c ⟨67,by omega⟩)

/-- A challenge as its block and its other bits. -/
def split (c : Bits (8*82)) : Fin 16 × Bits (8*82-4) :=
  (block c,fun i => c ⟨if i.val < 64 then i.val else i.val + 4,by have := i.isLt; split <;> omega⟩)

end Challenge

end Verity.Flock.Argument
