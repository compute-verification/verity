module

public import Proofs.Flock.Claims.GS.Radius

/-! The first word in either mode gives one column at each evaluation point.
Both agreement tests count positions where the entire column agrees. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open FlockSoundness FlockLevel3 Claims.GS

def columns {s d : ℕ} (w : Fin s → Fin (2 ^ d) → GF128) :=
  (List.finRange (2 ^ d)).map fun q => (q.val, fun ℓ => w ℓ q)

open Classical in
theorem mem_decodeColumns {T : Type} {s d : ℕ} (C : Claims.IRS GF128 T s)
    (rd : Reader C) (domain : C.dom = execArith.omega)
    (len : d ≤ 64) (many : 10000 < 2 ^ d * C.k)
    (radius : ℝ) (rate : 1 - radius = Real.sqrt ((C.k : ℝ) / ↑(2 ^ d : ℕ)) + 1 / 200)
    (w : Fin s → Fin (2 ^ d) → GF128) (M : T)
    (close : (1 - radius) * 2 ^ d ≤
      ((Finset.univ.filter fun q => ∀ ℓ, w ℓ q = C.enc M q.val ℓ).card : ℝ)) :
    M ∈ gsDecode C rf128 rd (1 - radius) (columns w) := by
  refine mem_gsDecode C rf128 rd ?_ _ ?_ ?_ _ ?_
  · rw [rate]; positivity
  · rw [columns, List.map_map]
    apply (List.nodup_finRange _).map
    intro x y eq
    apply Fin.ext
    change C.dom x.val = C.dom y.val at eq
    rw [domain] at eq
    exact execArith_correct.omega_injective d len x.isLt y.isLt eq
  · rw [columns, List.length_map, List.length_finRange, rate]
    exact johnsonCount_le_len (Nat.two_pow_pos _) many
  · unfold Claims.IRS.agreeCount
    rw [columns, List.length_map, List.length_finRange, List.filter_map, List.length_map]
    let P := fun q : Fin (2 ^ d) => C.enc M q.val = fun ℓ => w ℓ q
    change (1 - radius) * ↑(2 ^ d : ℕ) ≤ ↑(((List.finRange _).filter fun q => decide (P q)).length)
    rw [length_filter_finRange P, Nat.cast_pow, Nat.cast_ofNat]
    apply le_trans close
    apply Nat.cast_le.mpr
    apply Finset.card_le_card
    intro q hq
    simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hq ⊢
    exact funext fun ℓ => (hq ℓ).symm

end Constructions.FlockTyped.Deployed
