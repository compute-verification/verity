module

public import security.Proofs.Examples.Transfer.Guess

/-! One fresh ideal hash query per value. Check all replies and reveal
no feedback until the end. In round j the prover gets the answer d j
to its one query. The answer at a different, unqueried value is u j.
The independent table entries u are hidden from the prover.

A tape z records every public nonce, the queried answers d, and any
independent coins. We can even allow the prover to see this tape early.
For an online prover, sampling d first has the same law as answering the
queries in order, since each round uses a fresh random function once. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer
open Verity Program FullHash Classical
variable {W I J Y Z : Type} {h num den : Nat}

abbrev Tags (J : Type) (h : Nat) := J → Bits h

def verified (q target : J → Bool) (d u reply : Tags J h) :=
  ∀ j, reply j = if q j = target j then d j else u j

/-- Choose a mismatched coordinate before looking at any hidden entry.
Checking every reply means the prover must guess at least this one. -/
theorem wrong_value {us : List (Tags J h)} (fresh : Uniform us)
    {q target : J → Bool} (ne : q ≠ target) (d reply : Tags J h) :
    2^h * hits us (fun u => verified q target d u reply) ≤ us.length := by
  have diff : ∃ j, q j ≠ target j := by
    apply Classical.byContradiction
    intro no
    exact ne (funext fun j => Classical.byContradiction fun bad => no ⟨j,bad⟩)
  obtain ⟨j,hj⟩ := diff
  have le := hits.mono us (a := fun u => verified q target d u reply)
    (b := fun u => reply j = u j) (fun _ ok => by simpa [hj] using ok j)
  refine Nat.le_trans (Nat.mul_le_mul_left _ le) ?_
  let toggle (i : Fin h) (u : Tags J h) : Tags J h := fun l =>
    if l = j then flip i (u l) else u l
  refine guess fresh (fun _ => reply j) (fun u => u j) toggle ?_ (fun _ _ => rfl) ?_
  · intro i u
    funext l
    by_cases e : l = j <;> simp [toggle,e,FullHash.twice]
  · intro i u
    simp [toggle]

end Verity.Transfer
