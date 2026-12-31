module

public import constructions.Common.Count
public import Mathlib.Algebra.Ring.Defs
import Mathlib.Tactic.LinearCombination
import security.Proofs.Finite

/-! Agreement of affine functions on a square over an integral domain. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Constructions.Common

/-- Two different affine functions on a square agree in at most one
row's worth of points. It suffices that their constant terms differ. -/
theorem hits_plane {K : Type} [CommRing K] [IsDomain K] (xs : List K) (nd : xs.Nodup)
    (a b u v s t : K) (off : a ≠ b) :
    hits (Transfer.pairs xs xs) (fun p => a + u * p.1 + v * p.2 = b + s * p.1 + t * p.2) ≤ xs.length := by
  have unique : (Transfer.pairs xs xs).Nodup := nodup_product Prod.mk (fun _ _ _ _ => Prod.mk.inj) nd nd
  refine (hits.mono_mem _ (c := fun p => p ∈ Transfer.pairs xs xs ∧
    a + u * p.1 + v * p.2 = b + s * p.1 + t * p.2) fun _ mem eq => ⟨mem, eq⟩).trans ?_
  by_cases hu : u = s
  · subst u
    by_cases hv : v = t
    · subst v
      rw [hits.zero _ fun _ _ h => off (add_right_cancel (add_right_cancel h.2))]
      exact Nat.zero_le _
    refine Accounting.possibilities.count (f := Prod.fst) ⟨xs, le_rfl, ?_⟩ _ unique ?_
    · intro p hp
      obtain ⟨x, hx, hm⟩ := List.mem_flatMap.mp hp.1
      obtain ⟨y, _, rfl⟩ := List.mem_map.mp hm
      exact hx
    · rintro ⟨x, y⟩ ⟨x', y'⟩ ⟨_, h⟩ ⟨_, h'⟩ (e : x = x')
      subst x'
      exact Prod.ext rfl (sub_eq_zero.mp ((mul_eq_zero.mp
        (show (v - t) * (y - y') = 0 by linear_combination h - h')).resolve_left (sub_ne_zero.mpr hv)))
  · refine Accounting.possibilities.count (f := Prod.snd) ⟨xs, le_rfl, ?_⟩ _ unique ?_
    · intro p hp
      obtain ⟨x, _, hm⟩ := List.mem_flatMap.mp hp.1
      obtain ⟨y, hy, rfl⟩ := List.mem_map.mp hm
      exact hy
    · rintro ⟨x, y⟩ ⟨x', y'⟩ ⟨_, h⟩ ⟨_, h'⟩ (e : y = y')
      subst y'
      exact Prod.ext (sub_eq_zero.mp ((mul_eq_zero.mp
        (show (u - s) * (x - x') = 0 by linear_combination h - h')).resolve_left (sub_ne_zero.mpr hu))) rfl

end Constructions.FlockTyped
