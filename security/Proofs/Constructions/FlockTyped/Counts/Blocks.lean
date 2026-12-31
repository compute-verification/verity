module

public import Proofs.Constructions.FlockTyped.Counts.Draws

/-! The coins of a repetition as one block beside the rest: the list is, up to order, every choice of the other coins
joined to every choice of the block (`Splits`), so an event that holds on few blocks at each choice of the others holds
on few coins (`hits_splits`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity

/-- **The coins split into a block and the rest**: up to order, `coins` is every `outer` joined to every `inner`. -/
def Splits {C P Q : Type} (coins : List C) (outer : List P) (inner : List Q) (join : P → Q → C) : Prop :=
  coins.Perm ((Transfer.pairs outer inner).map fun pq => join pq.1 pq.2)

/-- **Counting one block**: an event on at most b of the blocks at each choice of the other coins holds on at most
    b times as many coins as there are choices of the others. -/
theorem hits_splits {C P Q : Type} (coins : List C) (outer : List P) (inner : List Q) (join : P → Q → C)
    (split : Splits coins outer inner join) (E : C → Prop) (b : Nat)
    (few : ∀ p ∈ outer, hits inner (fun q => E (join p q)) ≤ b) : hits coins E ≤ outer.length * b := by
  classical
  have hp : hits coins E = hits ((Transfer.pairs outer inner).map fun pq => join pq.1 pq.2) E := by
    unfold hits; exact split.countP_eq _
  rw [hp, Constructions.Common.hits_map]
  unfold Transfer.pairs
  rw [hits.rows]
  refine (sum_le outer few).trans (Nat.le_of_eq ?_)
  rw [sum_const]

end Constructions.FlockTyped
