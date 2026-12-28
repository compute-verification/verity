import Mathlib.Data.Fintype.Pigeonhole
import Mathlib.Data.Fintype.BigOperators
import security.Definitions.Protocols.Commitment
import evidence.Constructions.Flock.Reading

/-!
# Why the binding route to Core's `Coverage.sound` is closed for Flock

Core's `Coverage.sound` assumes `Commitment.Binding opens` of the relation `opens` in which a request's claim is read.
For Flock that relation is the opening relation of its row commitment, bit by bit (`Opens rowCommitment`), and it is
not binding (`not_binding`): the hypothesis is false there, so `Coverage.sound` over `moves` says nothing. The
theorems on Core's `spot` are therefore in extraction form (`Spot/Extracted.lean`, `Spot/Strategy.lean`): no binding is
assumed, and a run that reads a committed entry two ways is counted as a collision.
-/

set_option autoImplicit false

namespace FlockArgument.Spot

open Verity Verity.Flock.Argument Verity.Security

variable {Blind : Type} {width : Nat}

/-- One bit of one committed tuple: the commitment, its slot, the tuple's size and the bit's place in it. -/
structure BitKey (width : Nat) where
  slot : Nat
  commitment : Bits width
  size : Nat
  index : Nat

/-- **The opening relation of a commitment, bit by bit**: some tuple of the key's size and some randomness commit to
the key's commitment at its slot, and the tuple holds `z` at the key's index. -/
def Opens (commit : Commitment Blind width) (k : BitKey width) (z : Bool) : Prop :=
  ∃ (v : Bits k.size) (r : Blind), commit k.slot v r = k.commitment ∧ ∃ h : k.index < k.size, v ⟨k.index, h⟩ = z

/-- **The opening relation of Flock's row commitment is not binding.** Two different tuples of 1025 bits have one
commitment under one salt, since a commitment is 1024 bits. So Core's `Commitment.Binding` holds of no `opens` that
contains every opening. -/
theorem not_binding : ¬Commitment.Binding (Opens rowCommitment) := by
  intro binding
  obtain ⟨x, y, ne, same⟩ := Fintype.exists_ne_map_eq_of_card_lt
    (fun v : Bits 1025 => rowCommitment 0 v (fun _ => false)) (by
      show Fintype.card (Fin 1024 → Bool) < Fintype.card (Fin 1025 → Bool)
      rw [Fintype.card_fun, Fintype.card_fun, Fintype.card_bool, Fintype.card_fin, Fintype.card_fin]
      exact Nat.pow_lt_pow_right (by decide) (by decide))
  obtain ⟨j, differ⟩ := Function.ne_iff.mp ne
  exact differ (binding ⟨0, rowCommitment 0 x (fun _ => false), 1025, j.val⟩ (x j) (y j)
    ⟨x, _, rfl, j.isLt, rfl⟩ ⟨y, _, same.symm, j.isLt, rfl⟩)

end FlockArgument.Spot
